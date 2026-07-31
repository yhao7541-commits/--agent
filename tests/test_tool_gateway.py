import time

from pydantic import BaseModel

from tools.base import ToolDefinition, ToolPermission
from tools.customer_tools import reset_customer_memory_store
from tools.gateway import ToolGateway
from tools.registry import ToolRegistry, build_default_tool_registry
from tools.schemas import ToolExecutionContext


class CustomInput(BaseModel):
    value: str


class CustomOutput(BaseModel):
    accepted: bool


def test_unknown_tool_returns_controlled_error():
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute("missing_tool", {}, context)

    assert result.success is False
    assert result.error["code"] == "unknown_tool"
    assert context.trace_events[-1]["event_type"] == "tool_error"


def test_invalid_arguments_do_not_call_handler():
    calls = []

    def handler(arguments, context):
        calls.append(arguments)
        return {"accepted": True}

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="custom_tool",
            description="Custom test tool",
            permission=ToolPermission.READ,
            requires_confirmation=False,
            input_schema=CustomInput,
            output_schema=CustomOutput,
            handler=handler,
        )
    )
    gateway = ToolGateway(registry)
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute("custom_tool", {"wrong": "field"}, context)

    assert result.success is False
    assert result.error["code"] == "validation_error"
    assert calls == []


def test_unconfirmed_create_booking_is_rejected():
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute(
        "create_booking",
        {
            "service_type": "肩颈放松",
            "date": "2026-06-18",
            "time_window": "15:00",
            "customer_name": "user_001",
        },
        context,
    )

    assert result.success is False
    assert result.confirmation_required is True
    assert result.error["code"] == "confirmation_required"


def test_cancel_booking_requires_booking_id_schema():
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute(
        "cancel_booking",
        {
            "customer_name": "user_001",
        },
        context,
    )

    assert result.success is False
    assert result.error["code"] == "validation_error"


def test_confirmed_reschedule_booking_executes_with_existing_booking_id():
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(
        user_id="user_001",
        conversation_id="conv_001",
        trace_id="trace_001",
        confirmed_tools={"reschedule_booking"},
    )

    result = gateway.execute(
        "reschedule_booking",
        {
            "booking_id": "booking_5678",
            "new_date": "2026-06-18",
            "new_time_window": "15:00",
            "customer_name": "user_001",
        },
        context,
    )

    assert result.success is True
    assert result.output["booking_id"] == "booking_5678"
    assert result.output["status"] == "rescheduled"


def test_unconfirmed_customer_preference_write_is_rejected():
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute(
        "write_customer_preference",
        {
            "user_id": "user_001",
            "preference_type": "preference",
            "preference_value": "喜欢安静房间",
            "evidence": "我以后都喜欢安静一点的房间",
        },
        context,
    )

    assert result.success is False
    assert result.confirmation_required is True
    assert result.error["code"] == "confirmation_required"


def test_confirmed_customer_preference_write_executes():
    reset_customer_memory_store()
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(
        user_id="user_001",
        conversation_id="conv_001",
        trace_id="trace_001",
        confirmed_tools={"write_customer_preference"},
    )

    result = gateway.execute(
        "write_customer_preference",
        {
            "user_id": "user_001",
            "preference_type": "preference",
            "preference_value": "喜欢安静房间",
            "evidence": "我以后都喜欢安静一点的房间",
        },
        context,
    )

    assert result.success is True
    assert result.output["status"] == "created"
    assert any(event["event_type"] == "memory_written" for event in context.trace_events)


def test_confirmed_customer_preference_write_updates_duplicate_memory():
    reset_customer_memory_store()
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(
        user_id="user_001",
        conversation_id="conv_001",
        trace_id="trace_001",
        confirmed_tools={"write_customer_preference"},
    )
    arguments = {
        "user_id": "user_001",
        "preference_type": "preference",
        "preference_value": "喜欢安静房间",
        "evidence": "我以后都喜欢安静一点的房间",
    }

    first = gateway.execute("write_customer_preference", arguments, context)
    second = gateway.execute("write_customer_preference", arguments | {"evidence": "再次确认喜欢安静"}, context)

    assert first.success is True
    assert second.success is True
    assert second.output["memory_id"] == first.output["memory_id"]
    assert second.output["status"] == "updated"
    assert any(event["event_type"] == "memory_updated" for event in context.trace_events)


def test_lookup_customer_profile_returns_stored_preferences():
    reset_customer_memory_store()
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(
        user_id="user_001",
        conversation_id="conv_001",
        trace_id="trace_001",
        confirmed_tools={"write_customer_preference"},
    )
    gateway.execute(
        "write_customer_preference",
        {
            "user_id": "user_001",
            "preference_type": "preference",
            "preference_value": "喜欢安静房间",
            "evidence": "我以后都喜欢安静一点的房间",
        },
        context,
    )

    result = gateway.execute("lookup_customer_profile", {"user_id": "user_001"}, context)

    assert result.success is True
    assert "喜欢安静房间" in result.output["known_preferences"]


def test_confirmed_customer_memory_delete_removes_stored_preference():
    reset_customer_memory_store()
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(
        user_id="user_001",
        conversation_id="conv_001",
        trace_id="trace_001",
        confirmed_tools={"write_customer_preference"},
    )
    write_result = gateway.execute(
        "write_customer_preference",
        {
            "user_id": "user_001",
            "preference_type": "preference",
            "preference_value": "喜欢安静房间",
            "evidence": "我以后都喜欢安静一点的房间",
        },
        context,
    )

    unconfirmed_delete = gateway.execute(
        "delete_customer_memory",
        {"user_id": "user_001", "memory_id": write_result.output["memory_id"]},
        context,
    )
    confirmed_context = context.model_copy(
        update={"confirmed_tools": {"delete_customer_memory"}}
    )
    delete_result = gateway.execute(
        "delete_customer_memory",
        {"user_id": "user_001", "memory_id": write_result.output["memory_id"]},
        confirmed_context,
    )
    profile = gateway.execute("lookup_customer_profile", {"user_id": "user_001"}, context)

    assert unconfirmed_delete.success is False
    assert unconfirmed_delete.confirmation_required is True
    assert delete_result.success is True
    assert delete_result.output["status"] == "deleted"
    assert profile.output["known_preferences"] == []
    assert any(event["event_type"] == "memory_deleted" for event in confirmed_context.trace_events)


def test_read_tool_executes_without_confirmation_and_traces():
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute("search_services", {"query": "肩颈"}, context)

    assert result.success is True
    assert result.output["services"]
    assert context.trace_events[-1]["event_type"] == "tool_executed"
    assert context.trace_events[-1]["metadata"]["tool_name"] == "search_services"


def test_read_tool_retries_transient_handler_failure():
    calls = []

    def handler(arguments, context):
        calls.append(arguments)
        if len(calls) == 1:
            raise RuntimeError("temporary outage")
        return {"accepted": True}

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="retrying_read_tool",
            description="Retrying read test tool",
            permission=ToolPermission.READ,
            requires_confirmation=False,
            input_schema=CustomInput,
            output_schema=CustomOutput,
            handler=handler,
            max_retries=1,
        )
    )
    gateway = ToolGateway(registry)
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute("retrying_read_tool", {"value": "ok"}, context)

    assert result.success is True
    assert result.output == {"accepted": True}
    assert len(calls) == 2
    assert context.trace_events[-1]["event_type"] == "tool_executed"


def test_write_tool_does_not_retry_handler_failure():
    calls = []

    def handler(arguments, context):
        calls.append(arguments)
        raise RuntimeError("write failed")

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="non_retrying_write_tool",
            description="Non-retrying write test tool",
            permission=ToolPermission.WRITE,
            requires_confirmation=False,
            input_schema=CustomInput,
            output_schema=CustomOutput,
            handler=handler,
            max_retries=3,
        )
    )
    gateway = ToolGateway(registry)
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute("non_retrying_write_tool", {"value": "ok"}, context)

    assert result.success is False
    assert result.error["code"] == "tool_execution_error"
    assert len(calls) == 1


def test_handler_exception_message_is_sanitized():
    def handler(arguments, context):
        raise RuntimeError("database password=secret-token")

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="failing_read_tool",
            description="Failing read test tool",
            permission=ToolPermission.READ,
            requires_confirmation=False,
            input_schema=CustomInput,
            output_schema=CustomOutput,
            handler=handler,
            max_retries=0,
        )
    )
    gateway = ToolGateway(registry)
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute("failing_read_tool", {"value": "ok"}, context)

    assert result.success is False
    assert result.error["code"] == "tool_execution_error"
    assert "secret-token" not in result.error["message"]
    assert "password" not in result.error["message"]
    assert "secret-token" not in context.trace_events[-1]["error"]["message"]


def test_tool_timeout_returns_controlled_error():
    def handler(arguments, context):
        time.sleep(0.05)
        return {"accepted": True}

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="slow_read_tool",
            description="Slow read test tool",
            permission=ToolPermission.READ,
            requires_confirmation=False,
            input_schema=CustomInput,
            output_schema=CustomOutput,
            handler=handler,
            timeout_seconds=0.001,
        )
    )
    gateway = ToolGateway(registry)
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    result = gateway.execute("slow_read_tool", {"value": "ok"}, context)

    assert result.success is False
    assert result.error["code"] == "timeout"
    assert context.trace_events[-1]["event_type"] == "tool_error"


def test_default_registry_contains_staff_and_customer_read_tools():
    registry = build_default_tool_registry()

    assert registry.get("find_available_staff") is not None
    assert registry.get("lookup_customer_profile") is not None


def test_default_registry_uses_specific_booking_write_schemas():
    registry = build_default_tool_registry()

    assert registry.get("create_booking").input_schema.__name__ == "CreateBookingInput"
    assert registry.get("reschedule_booking").input_schema.__name__ == "RescheduleBookingInput"
    assert registry.get("cancel_booking").input_schema.__name__ == "CancelBookingInput"


def test_staff_and_customer_read_tools_execute_without_confirmation():
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(user_id="user_001", conversation_id="conv_001", trace_id="trace_001")

    staff_result = gateway.execute(
        "find_available_staff",
        {"service_type": "肩颈放松", "date": "2026-06-18", "time_window": "15:00"},
        context,
    )
    profile_result = gateway.execute("lookup_customer_profile", {"user_id": "user_001"}, context)

    assert staff_result.success is True
    assert staff_result.output["staff"]
    assert profile_result.success is True
    assert profile_result.output["user_id"] == "user_001"


def test_staff_lookup_accepts_recommendation_without_schedule_filters():
    gateway = ToolGateway(build_default_tool_registry())
    context = ToolExecutionContext(
        user_id="user_001",
        conversation_id="conv_recommendation",
        trace_id="trace_recommendation",
    )

    result = gateway.execute("find_available_staff", {}, context)

    assert result.success is True
    assert result.output["staff"][0]["name"] == "张伟"
    assert result.output["staff"][0]["availability_verified"] is False
    assert len(result.output["staff"]) == 3
    assert result.output["recommendation_run_id"]
    assert result.output["strategy_version"] == "technician-recommendation-v1"
