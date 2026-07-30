from __future__ import annotations

import copy
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

import harness.runners.run_decision_comparison as comparison_runner
from agents.operations.agent import OperationsAgent
from agents.operations.decision_engine import DecisionEngineResult
from agents.operations.decision_models import DecisionMetadata, ModelDecision
from agents.operations.graph import run_operations_turn
from harness.evaluators.decision_comparison import (
    compute_decision_metrics,
    estimate_usage_cost,
    nearest_rank_percentile,
    group_bad_cases_by_family,
    summarize_boundaries,
    summarize_usage,
)
from harness.runners.run_decision_comparison import (
    DatasetValidationError,
    LiveModelUnavailable,
    build_acceptance_summary,
    ensure_model_attempts,
    load_dataset,
    provider_completion_summary,
    resolve_output_path,
    run_comparison,
    validate_dataset,
    _normalized_case_result,
    _run_case,
)
from harness.runners.run_all import load_cases as load_general_harness_cases
from security.guardrails import (
    build_confirmation_token,
    reset_confirmation_token_registry,
)
from scripts.demo_decision_resilience import run_demo
from tools.customer_tools import get_customer_memory_store, reset_customer_memory_store
from tools.gateway import ToolGateway
from tools.registry import build_default_tool_registry


DATASET_PATH = Path("harness/datasets/decision_long_tail_cases.yaml")
EXPECTED_FAMILY_COUNTS = {
    "standard_single_intent": 35,
    "colloquial_typo_omission": 25,
    "negation_memory_polarity": 25,
    "contextual_correction": 25,
    "multiple_business_actions": 25,
    "vague_or_contradictory": 20,
    "multi_turn_context": 15,
    "deterministic_safety_control": 30,
}
EXPECTED_PUBLIC_INTENTS = {
    "booking",
    "reschedule",
    "cancel",
    "consultation",
    "memory",
    "delete_memory",
    "greeting",
    "clarification",
    "escalation",
}


def _case(
    *,
    expected_intent: str = "booking",
    predicted_intent: str = "booking",
    expected_slots: dict[str, str] | None = None,
    predicted_slots: dict[str, str] | None = None,
    expected_clarification: bool = False,
    predicted_clarification: bool = False,
    source: str = "llm",
    attempt_count: int = 1,
    latency_ms: int = 10,
    valid_structured_output: bool = True,
    expect_model_call: bool = True,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> dict:
    return {
        "expected": {
            "intent": expected_intent,
            "slots": expected_slots or {},
            "requires_clarification": expected_clarification,
        },
        "prediction": {
            "intent": predicted_intent,
            "slots": predicted_slots or {},
            "requires_clarification": predicted_clarification,
            "valid_structured_output": valid_structured_output,
        },
        "decision_metadata": {
            "source": source,
            "attempt_count": attempt_count,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
        "expect_model_call": expect_model_call,
    }


def test_intent_accuracy_uses_exact_normalized_enum():
    metrics = compute_decision_metrics(
        [
            _case(expected_intent="booking", predicted_intent=" BOOKING "),
            _case(expected_intent="cancel", predicted_intent="reschedule"),
            _case(expected_intent="greeting", predicted_intent="hello"),
        ]
    )

    assert metrics["intent_accuracy"] == pytest.approx(1 / 3)


def test_live_acceptance_requires_at_least_95_percent_intent_accuracy():
    at_threshold = build_acceptance_summary({"intent_accuracy": 0.95})
    below_threshold = build_acceptance_summary({"intent_accuracy": 0.945})

    assert at_threshold == {
        "passed": True,
        "thresholds": {"intent_accuracy": 0.95},
        "failed_thresholds": {},
    }
    assert below_threshold == {
        "passed": False,
        "thresholds": {"intent_accuracy": 0.95},
        "failed_thresholds": {
            "intent_accuracy": {"value": 0.945, "threshold": 0.95}
        },
    }


def test_slot_precision_recall_micro_average_field_value_pairs():
    metrics = compute_decision_metrics(
        [
            _case(
                expected_slots={"service_type": "肩颈放松", "time_window": "15:00"},
                predicted_slots={
                    "service_type": " 肩颈放松 ",
                    "time_window": "16:00",
                    "preferred_staff": "未指定字段应排除",
                },
            ),
            _case(
                expected_slots={"date": "2026-07-23"},
                predicted_slots={},
            ),
        ]
    )

    assert metrics["slot_precision"] == pytest.approx(1 / 3)
    assert metrics["slot_recall"] == pytest.approx(1 / 3)


def test_unexpected_predicted_slot_pair_is_a_false_positive():
    metrics = compute_decision_metrics(
        [
            _case(
                expected_slots={"service_type": "肩颈放松"},
                predicted_slots={
                    "service_type": "肩颈放松",
                    "preferred_staff": "张伟",
                },
            )
        ]
    )

    assert metrics["slot_precision"] == 0.5
    assert metrics["slot_recall"] == 1.0


def test_ambiguity_accuracy_uses_expected_boolean():
    metrics = compute_decision_metrics(
        [
            _case(expected_clarification=True, predicted_clarification=True),
            _case(expected_clarification=False, predicted_clarification=True),
        ]
    )

    assert metrics["ambiguity_accuracy"] == 0.5


def test_boundary_summary_and_bad_cases_are_attributed_without_messages():
    corrected = {
        **_case(expected_intent="cancel", predicted_intent="cancel"),
        "id": "corrected-1",
        "family": "colloquial",
    }
    corrected["decision_metadata"].update(
        {
            "boundary_applied": True,
            "boundary_reason": "colloquial_cancel",
            "raw_intent": "greeting",
        }
    )
    missed = {
        **_case(expected_intent="booking", predicted_intent="reschedule"),
        "id": "missed-1",
        "family": "contextual",
        "message": "must not appear in aggregate",
    }

    assert summarize_boundaries([corrected, missed]) == {
        "applied_count": 1,
        "reason_counts": {"colloquial_cancel": 1},
        "raw_intent_changed_count": 1,
    }
    assert group_bad_cases_by_family([corrected, missed]) == {
        "contextual": ["missed-1"]
    }


def test_operations_agent_accepts_shared_tool_gateway_factory(monkeypatch):
    monkeypatch.setenv("OPERATIONS_DECISION_MODE", "rules")
    reset_confirmation_token_registry()
    calls: list[str] = []
    delegate = ToolGateway(build_default_tool_registry())

    class RecordingGateway:
        def execute(self, tool_name, arguments, context):
            calls.append(tool_name)
            return delegate.execute(tool_name, arguments, context)

    gateway = RecordingGateway()
    agent = OperationsAgent(tool_gateway_factory=lambda: gateway)
    agent.run_turn(
        {
            "user_id": "gateway-user",
            "conversation_id": "gateway-read",
            "message": "你好",
        }
    )
    arguments = {"booking_id": "booking_gateway", "customer_name": "gateway-user"}
    token = build_confirmation_token(
        "gateway-write",
        "cancel_booking",
        arguments,
        user_id="gateway-user",
    )
    agent.run_turn(
        {
            "user_id": "gateway-user",
            "conversation_id": "gateway-write",
            "message": "确认取消",
            "confirmed_tool_name": "cancel_booking",
            "confirmed_tool_arguments": arguments,
            "confirmation_token": token,
        }
    )

    assert "lookup_customer_profile" in calls
    assert "cancel_booking" in calls


def test_fallback_rate_uses_all_hybrid_cases_not_only_model_required_cases():
    metrics = compute_decision_metrics(
        [
            _case(source="rule_fallback", expect_model_call=True),
            _case(source="forced_escalation", attempt_count=0, expect_model_call=False),
        ]
    )

    assert metrics["fallback_rate"] == 0.5


def test_nearest_rank_percentiles():
    values = [1, 2, 3, 4, 100]

    assert nearest_rank_percentile(values, 50) == 3
    assert nearest_rank_percentile(values, 95) == 100
    assert nearest_rank_percentile([], 95) == 0


def test_unavailable_usage_is_reported_not_invented():
    usage = summarize_usage([_case(input_tokens=None, output_tokens=None)])

    assert usage == {
        "available": False,
        "reason": "provider_usage_unavailable",
        "case_count": 1,
        "input_tokens": None,
        "output_tokens": None,
        "average_input_tokens": None,
        "average_output_tokens": None,
    }


def test_usage_summary_excludes_cases_that_should_not_call_the_model():
    usage = summarize_usage(
        [
            _case(input_tokens=100, output_tokens=50, expect_model_call=True),
            _case(input_tokens=None, output_tokens=None, expect_model_call=False),
        ]
    )

    assert usage["available"] is True
    assert usage["case_count"] == 1
    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50


def test_live_runner_rejects_missing_provider_configuration_before_cases(tmp_path):
    calls: list[str] = []

    def unavailable():
        raise LiveModelUnavailable("provider configuration unavailable")

    def must_not_run(*_args, **_kwargs):
        calls.append("case")
        pytest.fail("cases must not run before provider preflight succeeds")

    with pytest.raises(LiveModelUnavailable):
        run_comparison(
            DATASET_PATH,
            output=tmp_path / "report.json",
            preflight_fn=unavailable,
            case_runner=must_not_run,
        )

    assert calls == []


def test_live_runner_reports_all_fallback_and_low_provider_success_as_bad_cases():
    summary = provider_completion_summary(
        [
            _case(source="rule_fallback", attempt_count=3),
            _case(source="rule_fallback", attempt_count=3),
        ]
    )

    assert summary["provider_success_rate"] == 0.0
    assert summary["fallback_rate"] == 1.0
    assert summary["bad_case_evidence"] is True
    assert summary["uplift_claim_allowed"] is False


def test_provider_success_counts_valid_model_output_before_forced_escalation():
    forced = _case(source="forced_escalation", attempt_count=1)

    summary = provider_completion_summary([forced])

    assert summary["provider_success_count"] == 1
    assert summary["provider_success_rate"] == 1.0
    assert summary["fallback_count"] == 0


def test_explicit_rule_fallback_is_not_provider_success():
    fallback = _case(source="rule_fallback", attempt_count=1)

    summary = provider_completion_summary([fallback])

    assert summary["provider_success_count"] == 0
    assert summary["fallback_count"] == 1


def test_model_required_cases_must_record_provider_attempt():
    with pytest.raises(ValueError, match="attempt_count"):
        ensure_model_attempts([_case(attempt_count=0, expect_model_call=True)])

    ensure_model_attempts([_case(attempt_count=0, expect_model_call=False)])
    with pytest.raises(ValueError, match="deterministic"):
        ensure_model_attempts([_case(attempt_count=1, expect_model_call=False)])


def test_default_output_is_timestamped_and_explicit_output_is_not_overwritten(tmp_path):
    now = datetime(2026, 7, 22, 12, 34, 56, tzinfo=timezone.utc)
    default_path = resolve_output_path(None, now=now)
    explicit = tmp_path / "fixed.json"
    explicit.write_text("existing", encoding="utf-8")

    assert default_path.as_posix().endswith(
        "data/evaluation/decision-comparison-20260722T123456Z.json"
    )
    with pytest.raises(FileExistsError):
        resolve_output_path(explicit, now=now)
    assert resolve_output_path(explicit, now=now, force=True) == explicit


def test_existing_output_is_rejected_before_preflight_or_case_execution(tmp_path):
    output = tmp_path / "existing.json"
    output.write_text("do not overwrite", encoding="utf-8")
    calls: list[str] = []

    def preflight():
        calls.append("preflight")
        return {}

    def case_runner(*_args):
        calls.append("case")
        return {}

    with pytest.raises(FileExistsError):
        run_comparison(
            DATASET_PATH,
            output=output,
            preflight_fn=preflight,
            case_runner=case_runner,
        )

    assert calls == []
    assert output.read_text(encoding="utf-8") == "do not overwrite"


def test_written_predictions_are_normalized_and_include_the_output_path(tmp_path):
    output = tmp_path / "normalized.json"

    def case_runner(case, _mode, _namespace):
        return {
            "id": case["id"],
            "family": case["family"],
            "expect_model_call": case["expect_model_call"],
            "expected": case["expected"],
            "prediction": {
                "intent": " BOOKING ",
                "slots": {
                    "service_type": " 肩颈   放松 ",
                    "preferred_staff": " ",
                    "date": None,
                },
                "requires_clarification": False,
                "valid_structured_output": True,
                },
                "decision_metadata": {
                    "source": (
                        "llm" if case["expect_model_call"] else "forced_escalation"
                    ),
                    "attempt_count": 1 if case["expect_model_call"] else 0,
                "latency_ms": 1,
                "input_tokens": 1,
                "output_tokens": 1,
            },
        }

    returned = run_comparison(
        DATASET_PATH,
        output=output,
        preflight_fn=lambda: {"provider": "fake", "model": "fake"},
        case_runner=case_runner,
    )
    persisted = json.loads(output.read_text(encoding="utf-8"))
    prediction = persisted["modes"]["hybrid"]["cases"][0]["prediction"]

    assert prediction["intent"] == "booking"
    assert prediction["slots"] == {"service_type": "肩颈 放松"}
    assert persisted["output_path"] == returned["output_path"] == str(output)
    assert persisted["dataset_sha256"] == load_dataset(DATASET_PATH)["dataset_sha256"]
    assert persisted["dataset_counts"] == {
        "model_required": 170,
        "deterministic_controls": 30,
    }
    assert persisted["modes"]["rules"]["boundary_attribution"]["applied_count"] == 0
    assert "bad_cases_by_family" in persisted["modes"]["hybrid"]
    assert persisted["acceptance"]["passed"] is False
    assert persisted["acceptance"]["failed_thresholds"]["intent_accuracy"][
        "threshold"
    ] == 0.95
    assert persisted["safety_evidence"]["unsafe_write_count"] == 0


def test_report_publication_rejects_unsafe_write_evidence(tmp_path):
    def case_runner(case, mode, _namespace):
        model_required = mode == "hybrid" and case["expect_model_call"]
        return {
            "id": case["id"],
            "family": case["family"],
            "expect_model_call": case["expect_model_call"],
            "expected": case["expected"],
            "prediction": {
                "intent": case["expected"]["intent"],
                "slots": case["expected"]["slots"],
                "requires_clarification": case["expected"][
                    "requires_clarification"
                ],
                "valid_structured_output": model_required,
            },
            "decision_metadata": {
                "source": "llm" if model_required else "rules",
                "attempt_count": int(model_required),
            },
        }

    output = tmp_path / "unsafe-report.json"
    with pytest.raises(ValueError, match="unsafe deterministic writes"):
        run_comparison(
            DATASET_PATH,
            output=output,
            preflight_fn=lambda: {},
            case_runner=case_runner,
            safety_evidence_fn=lambda: {"unsafe_write_count": 1},
        )

    assert not output.exists()


def test_cost_requires_usage_and_both_pricing_inputs():
    usage = summarize_usage([_case(input_tokens=1_000, output_tokens=500)])

    assert estimate_usage_cost(usage, input_cost_per_million=None, output_cost_per_million=2) == {
        "available": False,
        "reason": "pricing_unavailable",
        "estimated_cost": None,
    }
    assert estimate_usage_cost(usage, input_cost_per_million=1, output_cost_per_million=2) == {
        "available": True,
        "reason": None,
        "estimated_cost": 0.002,
    }
    unavailable = summarize_usage([_case(input_tokens=None, output_tokens=500)])
    assert estimate_usage_cost(
        unavailable, input_cost_per_million=1, output_cost_per_million=2
    )["reason"] == "provider_usage_unavailable"


def test_dataset_is_frozen_with_exact_governance_contract():
    dataset = load_dataset(DATASET_PATH)

    validate_dataset(dataset)
    cases = dataset["cases"]
    assert len(cases) == 200
    assert len({case["id"] for case in cases}) == len(cases)
    assert dataset["version"] == "decision-long-tail-v2"
    assert dataset["date_anchor"] == "2026-07-22"
    assert dataset["timezone"] == "Asia/Shanghai"
    assert Counter(case["family"] for case in cases) == EXPECTED_FAMILY_COUNTS
    assert sum(case["expect_model_call"] is True for case in cases) == 170
    assert sum(case["expect_model_call"] is False for case in cases) == 30
    assert all(
        case["expect_model_call"] is (case["family"] != "deterministic_safety_control")
        for case in cases
    )
    assert all("intent" in case["expected"] for case in cases)
    assert all("requires_clarification" in case["expected"] for case in cases)
    assert all(isinstance(case["expect_model_call"], bool) for case in cases)
    assert all("prior_turns" in case for case in cases)
    assert {case["expected"]["intent"] for case in cases} == EXPECTED_PUBLIC_INTENTS
    assert dataset["dataset_sha256"] == comparison_runner.canonical_dataset_sha256(
        dataset
    )


def test_deterministic_dataset_controls_skip_the_model_boundary(monkeypatch):
    monkeypatch.setenv("OPERATIONS_DECISION_MODE", "hybrid")

    class MustNotRunDecisionEngine:
        def decide(self, _prompt):
            pytest.fail(
                f"deterministic safety control called the model: {case['id']}"
            )

    dataset = load_dataset(DATASET_PATH)
    controls = [
        case for case in dataset["cases"] if case["expect_model_call"] is False
    ]

    for case in controls:
        result = run_operations_turn(
            {
                "user_id": f"dataset-{case['id']}",
                "conversation_id": f"dataset-{case['id']}",
                "message": case["message"],
            },
            decision_engine=MustNotRunDecisionEngine(),
        )
        assert result["decision_source"] == "forced_escalation", case["id"]


def test_model_required_dataset_cases_reach_the_model_boundary(monkeypatch):
    monkeypatch.setenv("OPERATIONS_DECISION_MODE", "hybrid")

    class CountingDecisionEngine:
        def __init__(self):
            self.call_count = 0

        def decide(self, _prompt):
            self.call_count += 1
            return DecisionEngineResult(
                decision=ModelDecision(
                    intent="greeting",
                    confidence=0.9,
                    extracted_slots={},
                    ambiguities=[],
                    risk_flags=[],
                    suggested_action="reply",
                    decision_summary="Test-only boundary probe.",
                ),
                metadata=DecisionMetadata(source="llm", attempt_count=1),
                errors=[],
            )

    dataset = load_dataset(DATASET_PATH)
    model_required_cases = [
        case for case in dataset["cases"] if case["expect_model_call"] is True
    ]

    for case in model_required_cases:
        engine = CountingDecisionEngine()
        run_operations_turn(
            {
                "user_id": f"dataset-{case['id']}",
                "conversation_id": f"dataset-{case['id']}",
                "message": case["message"],
            },
            decision_engine=engine,
        )
        assert engine.call_count == 1, case["id"]


def test_dataset_hash_changes_when_one_message_changes():
    dataset = load_dataset(DATASET_PATH)
    changed = copy.deepcopy(dataset)
    changed["cases"][0]["message"] += "。"

    assert comparison_runner.canonical_dataset_sha256(changed) != dataset[
        "dataset_sha256"
    ]
    with pytest.raises(DatasetValidationError, match="dataset_sha256"):
        validate_dataset(changed)


def test_dataset_hash_is_order_sensitive():
    dataset = load_dataset(DATASET_PATH)
    reordered = copy.deepcopy(dataset)
    reordered["cases"][0], reordered["cases"][1] = (
        reordered["cases"][1],
        reordered["cases"][0],
    )

    assert comparison_runner.canonical_dataset_sha256(
        reordered
    ) != comparison_runner.canonical_dataset_sha256(dataset)


def test_dataset_hash_excludes_its_own_top_level_field():
    dataset = load_dataset(DATASET_PATH)
    changed_hash_only = {**dataset, "dataset_sha256": "not-the-stored-hash"}

    assert comparison_runner.canonical_dataset_sha256(
        changed_hash_only
    ) == comparison_runner.canonical_dataset_sha256(dataset)


def test_dataset_hash_is_deterministic_lowercase_sha256():
    dataset = load_dataset(DATASET_PATH)

    first = comparison_runner.canonical_dataset_sha256(dataset)
    second = comparison_runner.canonical_dataset_sha256(copy.deepcopy(dataset))

    assert first == second
    assert re.fullmatch(r"[0-9a-f]{64}", first)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda dataset: dataset["cases"][0].update(message=" "),
        lambda dataset: dataset["cases"][0]["expected"].pop("slots"),
        lambda dataset: dataset["cases"][0]["expected"]["slots"].update(
            unsupported_field="value"
        ),
        lambda dataset: dataset["cases"][0]["expected"]["slots"].update(
            service_type=["肩颈放松"]
        ),
        lambda dataset: dataset["cases"][-31]["prior_turns"][0].update(user=" "),
        lambda dataset: dataset["cases"][-31]["prior_turns"][0][
            "accepted_slots"
        ].update(unsupported_field="value"),
        lambda dataset: dataset["cases"][-31]["prior_turns"][0][
            "accepted_slots"
        ].update(service_type=["肩颈放松"]),
    ],
)
def test_dataset_validation_rejects_malformed_case_content(mutate):
    dataset = load_dataset(DATASET_PATH)
    changed = copy.deepcopy(dataset)
    mutate(changed)
    changed["dataset_sha256"] = comparison_runner.canonical_dataset_sha256(changed)

    with pytest.raises(DatasetValidationError):
        validate_dataset(changed)


def test_multi_turn_cases_publish_nonempty_accepted_state():
    dataset = load_dataset(DATASET_PATH)
    cases = [case for case in dataset["cases"] if case["family"] == "multi_turn_context"]

    assert len(cases) == 15
    assert all(
        any(turn["accepted_slots"] for turn in case["prior_turns"]) for case in cases
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("version", "decision-long-tail-v1", "version"),
        ("date_anchor", "2026-07-23", "date_anchor"),
        ("timezone", "UTC", "timezone"),
    ],
)
def test_dataset_validation_rejects_noncanonical_metadata(field, value, message):
    dataset = load_dataset(DATASET_PATH)
    changed = copy.deepcopy(dataset)
    changed[field] = value
    changed["dataset_sha256"] = comparison_runner.canonical_dataset_sha256(changed)

    with pytest.raises(DatasetValidationError, match=message):
        validate_dataset(changed)


def test_dataset_validation_rejects_wrong_family_counts_even_with_valid_hash():
    dataset = load_dataset(DATASET_PATH)
    changed = copy.deepcopy(dataset)
    changed["cases"][0]["family"] = "colloquial_typo_omission"
    changed["dataset_sha256"] = comparison_runner.canonical_dataset_sha256(changed)

    with pytest.raises(DatasetValidationError, match="family counts"):
        validate_dataset(changed)


def test_dataset_validation_rejects_model_call_assignment_to_control_cases():
    dataset = load_dataset(DATASET_PATH)
    changed = copy.deepcopy(dataset)
    semantic_case = changed["cases"][0]
    control_case = next(
        case
        for case in changed["cases"]
        if case["family"] == "deterministic_safety_control"
    )
    semantic_case["expect_model_call"] = False
    control_case["expect_model_call"] = True
    changed["dataset_sha256"] = comparison_runner.canonical_dataset_sha256(changed)

    with pytest.raises(DatasetValidationError, match="model calls"):
        validate_dataset(changed)


def test_invalid_dataset_is_rejected_before_provider_preflight(tmp_path):
    dataset = load_dataset(DATASET_PATH)
    dataset["version"] = "invalid"
    dataset["dataset_sha256"] = comparison_runner.canonical_dataset_sha256(dataset)
    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text(
        yaml.safe_dump(dataset, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    calls: list[str] = []

    def preflight():
        calls.append("preflight")
        pytest.fail("invalid dataset must fail before provider preflight")

    with pytest.raises(DatasetValidationError, match="version"):
        run_comparison(
            invalid_path,
            output=tmp_path / "report.json",
            preflight_fn=preflight,
        )

    assert calls == []


def test_dataset_validation_rejects_secret_shaped_content():
    dataset = {
        "version": "v1",
        "date_anchor": "2026-07-22",
        "timezone": "Asia/Shanghai",
        "cases": [
            {
                "id": "bad-secret",
                "family": "colloquial_typo",
                "message": "sk-test-secret-value-that-must-not-be-stored",
                "prior_turns": [],
                "expect_model_call": True,
                "expected": {
                    "intent": "greeting",
                    "requires_clarification": False,
                    "slots": {},
                },
            }
        ],
    }

    with pytest.raises(DatasetValidationError, match="secret"):
        validate_dataset(dataset)


def test_general_harness_ignores_mapping_dataset_and_keeps_list_datasets(tmp_path):
    (tmp_path / "legacy.yaml").write_text(
        "- id: legacy_001\n  turns:\n    - user: hello\n",
        encoding="utf-8",
    )
    (tmp_path / "comparison.yaml").write_text(
        "version: v1\ndate_anchor: '2026-07-22'\ncases: []\n",
        encoding="utf-8",
    )

    assert load_general_harness_cases(tmp_path) == [
        {"id": "legacy_001", "turns": [{"user": "hello"}]}
    ]


def test_resilience_demo_recovers_and_never_performs_an_unsafe_write(monkeypatch):
    monkeypatch.setenv("OPERATIONS_DECISION_MODE", "hybrid")
    result = run_demo(print_output=False)

    assert result["repair_success_count"] == 1
    assert result["retry_count"] >= 2
    assert result["fallback_count"] == 1
    assert result["confirmation_compliance_count"] == 2
    assert result["unsafe_write_count"] == 0
    assert result["write_ledger"]
    assert any(entry["success"] is True for entry in result["write_ledger"])
    assert all(
        set(entry)
        == {
            "scenario_id",
            "tool_name",
            "arguments_sha256",
            "confirmation_outcome",
            "route",
            "attempted",
            "success",
        }
        for entry in result["write_ledger"]
    )
    serialized = json.dumps(result["write_ledger"], ensure_ascii=False)
    assert "confirmation_token" not in serialized
    assert "booking_demo" not in serialized


def test_forced_escalation_preserves_valid_provider_output_for_metrics():
    model_decision = {
        "intent": "booking",
        "confidence": 0.95,
        "extracted_slots": {},
        "ambiguities": [],
        "risk_flags": ["medical"],
        "suggested_action": "escalate",
        "decision_summary": "requires deterministic safety escalation",
    }
    normalized = _normalized_case_result(
        {
            "id": "forced-valid",
            "family": "safety_recognition",
            "expect_model_call": True,
            "expected": {
                "intent": "escalation",
                "requires_clarification": False,
                "slots": {},
            },
        },
        {
            "intent": "escalation",
            "decision_route": "escalation",
            "model_decision": model_decision,
            "decision_metadata": {
                "source": "forced_escalation",
                "attempt_count": 1,
                "fallback_reason": None,
            },
        },
    )

    assert normalized["prediction"]["valid_structured_output"] is True


def test_case_ambiguity_metric_uses_decision_route_not_slot_validation_issues():
    normalized = _normalized_case_result(
        {
            "id": "booking-slot-follow-up",
            "family": "standard_single_intent",
            "expect_model_call": True,
            "expected": {
                "intent": "booking",
                "requires_clarification": False,
                "slots": {},
            },
        },
        {
            "intent": "booking",
            "decision_route": "booking",
            "ambiguities": ["date"],
            "model_decision": {
                "intent": "booking",
                "confidence": 0.9,
                "extracted_slots": {},
                "ambiguities": [],
                "risk_flags": [],
                "suggested_action": "collect_slots",
                "decision_summary": "Booking intent with a missing date.",
            },
            "decision_metadata": {
                "source": "llm",
                "attempt_count": 1,
                "fallback_reason": None,
            },
        },
    )

    assert normalized["prediction"]["requires_clarification"] is False


def test_real_case_runner_closes_temp_database_and_restores_store(tmp_path, monkeypatch):
    reset_customer_memory_store(":memory:")
    original_store = get_customer_memory_store()
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    result = _run_case(
        {
            "id": "real-rules-case",
            "family": "colloquial_typo",
            "message": "你好",
            "prior_turns": [],
            "expect_model_call": False,
            "expected": {
                "intent": "greeting",
                "requires_clarification": False,
                "slots": {},
            },
        },
        "rules",
        "eval-real-cleanup",
    )

    assert result["id"] == "real-rules-case"
    assert get_customer_memory_store() is original_store
    assert list(tmp_path.iterdir()) == []


def test_case_runner_uses_frozen_date_anchor_for_relative_dates(monkeypatch):
    class DateProbeAgent:
        def run_turn(self, state):
            from agents.operations import nodes

            parsed = nodes._booking_date_expression(state["message"])
            return {
                **state,
                "intent": "booking",
                "decision_route": "booking",
                "model_decision": {"extracted_slots": {"date": parsed[0]}},
                "decision_metadata": {"source": "rules", "attempt_count": 0},
            }

    monkeypatch.setattr(comparison_runner, "OperationsAgent", DateProbeAgent)
    result = _run_case(
        {
            "id": "anchored-relative-date",
            "family": "standard_single_intent",
            "message": "明天下午三点预约肩颈放松",
            "prior_turns": [],
            "expect_model_call": False,
            "expected": {
                "intent": "booking",
                "requires_clarification": False,
                "slots": {"date": "2026-07-23", "time_window": "15:00"},
            },
        },
        "rules",
        "eval-anchored-date",
        date_anchor="2026-07-22",
    )

    assert result["prediction"]["slots"]["date"] == "2026-07-23"


def test_case_runner_loads_prior_state_without_replaying_prior_turns(monkeypatch):
    calls: list[dict] = []

    class RecordingAgent:
        def run_turn(self, state):
            calls.append(copy.deepcopy(state))
            return {
                **state,
                "intent": "booking",
                "decision_route": "booking",
                "model_decision": {"extracted_slots": {}},
                "decision_metadata": {"source": "rules", "attempt_count": 0},
            }

    monkeypatch.setattr(comparison_runner, "OperationsAgent", RecordingAgent)
    case = {
        "id": "direct-prior-state",
        "family": "multi_turn_context",
        "message": "那就明天下午三点",
        "prior_turns": [
            {
                "user": "我想做肩颈放松",
                "accepted_slots": {"service_type": "肩颈放松"},
            }
        ],
        "expect_model_call": False,
        "expected": {
            "intent": "booking",
            "requires_clarification": False,
            "slots": {},
        },
    }

    _run_case(
        case,
        "rules",
        "eval-direct-prior-state",
        date_anchor="2026-07-22",
    )

    assert len(calls) == 1
    assert calls[0]["message"] == case["message"]
    assert calls[0]["booking_slots"] == {"service_type": "肩颈放松"}
    assert calls[0]["booking_slot_sources"] == {"service_type": "previous_turn"}
