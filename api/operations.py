from typing import Any
import os

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from agents.operations import OperationsAgent
from agents.operations.decision_models import (
    BoundaryReason,
    DecisionIntent,
    DecisionSource,
)
from observability.replay import format_replay
from observability.trace_schema import TraceEvent
from observability.trace_store import JsonlTraceStore
from security.guardrails import MAX_CONFIRMATION_ID_BYTES


router = APIRouter(prefix="/api/operations", tags=["Operations Agent"])
TRACE_STORE_PATH_ENV = "OPERATIONS_TRACE_STORE_PATH"
operations_agent = OperationsAgent()


class OperationsChatRequest(BaseModel):
    user_id: str = "local_user"
    conversation_id: str
    message: str
    booking_slots: dict[str, Any] = Field(default_factory=dict)
    booking_slot_sources: dict[str, str] = Field(default_factory=dict)
    confirmation_decision: str | None = None
    confirmed_tool_name: str | None = None
    confirmed_tool_arguments: dict[str, Any] = Field(default_factory=dict)
    confirmation_token: str | None = None

    @field_validator("user_id", "conversation_id", mode="before")
    @classmethod
    def replace_invalid_utf8_identifier(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                raise HTTPException(
                    status_code=422,
                    detail="Identifier must contain valid UTF-8 text.",
                ) from None
        return value

    @field_validator("user_id", "conversation_id")
    @classmethod
    def validate_identifier_size(cls, value: str) -> str:
        try:
            encoded = value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("Identifier must contain valid UTF-8 text.") from exc
        if len(encoded) > MAX_CONFIRMATION_ID_BYTES:
            raise ValueError(
                f"Identifier must be at most {MAX_CONFIRMATION_ID_BYTES} UTF-8 bytes."
            )
        return value


class OperationsDecisionResponse(BaseModel):
    source: DecisionSource
    intent: str
    confidence: float
    route: str | None = None
    attempt_count: int = 0
    repair_count: int = 0
    fallback_reason: str | None = None
    provider: str | None = None
    model: str | None = None
    latency_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    boundary_applied: bool = False
    boundary_reason: BoundaryReason | None = None
    raw_intent: DecisionIntent | None = None


class OperationsChatResponse(BaseModel):
    reply: str
    intent: str
    confirmation_required: bool = False
    confirmation_request: dict[str, Any] = Field(default_factory=dict)
    booking_slots: dict[str, Any] = Field(default_factory=dict)
    booking_slot_sources: dict[str, str] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    trace_id: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    executed_tools: list[dict[str, Any]] = Field(default_factory=list)
    memory_proposals: list[dict[str, Any]] = Field(default_factory=list)
    customer_context: dict[str, Any] = Field(default_factory=dict)
    memory_used: bool = False
    applied_customer_memories: list[dict[str, Any]] = Field(default_factory=list)
    rag_used: bool = False
    rag_citations: dict[str, Any] = Field(default_factory=dict)
    escalated: bool = False
    recommendation: dict[str, Any] | None = None
    decision: OperationsDecisionResponse


class OperationsTraceResponse(BaseModel):
    trace_id: str
    conversation_id: str
    events: list[TraceEvent] = Field(default_factory=list)
    replay: str


@router.post("/chat", response_model=OperationsChatResponse)
async def chat(request: OperationsChatRequest) -> OperationsChatResponse:
    result = await operations_agent.arun_turn(request.model_dump(exclude_unset=True))
    _persist_trace_events(result)
    return OperationsChatResponse(
        reply=result.get("reply", ""),
        intent=result.get("intent", "unknown"),
        confirmation_required=result.get("confirmation_required", False),
        confirmation_request=result.get("confirmation_request", {}),
        booking_slots=result.get("booking_slots", {}),
        booking_slot_sources=result.get("booking_slot_sources", {}),
        missing_slots=result.get("missing_slots", []),
        trace_id=result.get("trace_id", ""),
        tool_calls=result.get("tool_plan", []),
        executed_tools=result.get("tool_results", []),
        memory_proposals=result.get("memory_proposals", []),
        customer_context=result.get("customer_context", {}),
        memory_used=result.get("memory_used", False),
        applied_customer_memories=result.get("applied_customer_memories", []),
        rag_used=result.get("rag_used", False),
        rag_citations=result.get("rag_citations", {}),
        escalated=result.get("escalated", False),
        recommendation=_extract_recommendation(result),
        decision=_build_decision_response(result),
    )


@router.get("/traces/{trace_id}", response_model=OperationsTraceResponse)
async def get_trace(trace_id: str) -> OperationsTraceResponse:
    trace_store_path = os.getenv(TRACE_STORE_PATH_ENV)
    if not trace_store_path:
        raise HTTPException(status_code=404, detail="Trace store is not configured.")

    try:
        events = JsonlTraceStore(trace_store_path).read_trace(trace_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail="Trace could not be read.") from exc

    if not events:
        raise HTTPException(status_code=404, detail="Trace not found.")

    return OperationsTraceResponse(
        trace_id=trace_id,
        conversation_id=events[0].conversation_id,
        events=events,
        replay=format_replay(events),
    )


def _persist_trace_events(result: dict[str, Any]) -> None:
    trace_store_path = os.getenv(TRACE_STORE_PATH_ENV)
    if not trace_store_path:
        return

    store = JsonlTraceStore(trace_store_path)
    try:
        for event_data in result.get("trace_events", []):
            store.append(TraceEvent.model_validate(event_data))
    except Exception:
        return


def _extract_recommendation(result: dict[str, Any]) -> dict[str, Any] | None:
    for tool_result in result.get("tool_results", []):
        if (
            tool_result.get("tool_name") == "find_available_staff"
            and tool_result.get("success")
        ):
            output = tool_result.get("output", {})
            return {
                "recommendation_run_id": output.get("recommendation_run_id"),
                "strategy_version": output.get("strategy_version"),
                "staff": output.get("staff", []),
            }
    return None


def _build_decision_response(result: dict[str, Any]) -> OperationsDecisionResponse:
    metadata = result.get("decision_metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return OperationsDecisionResponse(
        source=str(metadata.get("source") or result.get("decision_source") or "rules"),
        intent=str(result.get("intent") or "unknown"),
        confidence=float(result.get("confidence") or 0.0),
        route=result.get("decision_route") or None,
        attempt_count=int(metadata.get("attempt_count") or 0),
        repair_count=int(metadata.get("repair_count") or 0),
        fallback_reason=metadata.get("fallback_reason"),
        provider=metadata.get("provider"),
        model=metadata.get("model"),
        latency_ms=int(metadata.get("latency_ms") or 0),
        input_tokens=metadata.get("input_tokens"),
        output_tokens=metadata.get("output_tokens"),
        boundary_applied=bool(metadata.get("boundary_applied", False)),
        boundary_reason=metadata.get("boundary_reason"),
        raw_intent=metadata.get("raw_intent"),
    )
