import pytest
import yaml
from pydantic import ValidationError
from pathlib import Path

from agents.operations.decision_boundaries import analyze_intent_boundary
from agents.operations.decision_models import BoundaryResolution


@pytest.mark.parametrize(
    ("message", "accepted_slots", "intent", "reason", "clarification"),
    [
        (
            "不要记住我刚才说的力度偏好",
            {},
            "delete_memory",
            "explicit_delete_memory",
            False,
        ),
        (
            "把 booking_2048 这个单撤掉",
            {},
            "cancel",
            "colloquial_cancel",
            False,
        ),
        (
            "不对，改成明天下午四点",
            {"service_type": "肩颈放松"},
            "booking",
            "new_booking_correction",
            False,
        ),
        (
            "把 booking_3001 改到明天十点",
            {},
            "reschedule",
            "existing_booking_change",
            False,
        ),
        (
            "改到明天十点",
            {"booking_id": "booking_3002"},
            "reschedule",
            "existing_booking_change",
            False,
        ),
        (
            "取消 booking_6001，再约明天下午",
            {},
            "clarification",
            "multiple_business_actions",
            True,
        ),
    ],
)
def test_resolves_stable_business_boundaries(
    message,
    accepted_slots,
    intent,
    reason,
    clarification,
):
    result = analyze_intent_boundary(message, accepted_slots)

    assert result.outcome == "resolved"
    assert result.intent == intent
    assert result.reason == reason
    assert result.requires_clarification is clarification


@pytest.mark.parametrize(
    ("message", "accepted_slots"),
    [
        ("记住我不喜欢太大力度", {}),
        ("预约足疗并备注安静房间", {}),
        ("查询并确认明天下午是否有空", {}),
        ("把这个单撤掉", {}),
        ("改成明天下午四点", {}),
        ("我还没决定要不要取消 booking_2048", {}),
    ],
)
def test_defers_when_no_high_confidence_boundary_exists(message, accepted_slots):
    result = analyze_intent_boundary(message, accepted_slots)

    assert result == BoundaryResolution(outcome="defer")


def test_single_booking_action_with_multiple_slot_changes_is_not_multi_action():
    result = analyze_intent_boundary(
        "把 booking_3003 改到明天下午四点并换成足疗",
        {},
    )

    assert result.intent == "reschedule"
    assert result.reason == "existing_booking_change"


@pytest.mark.parametrize(
    "payload",
    [
        {"outcome": "resolved"},
        {"outcome": "defer", "intent": "booking"},
        {
            "outcome": "resolved",
            "intent": "clarification",
            "reason": "multiple_business_actions",
            "requires_clarification": False,
        },
    ],
)
def test_boundary_resolution_rejects_inconsistent_contracts(payload):
    with pytest.raises(ValidationError):
        BoundaryResolution.model_validate(payload)


def test_resolved_boundaries_never_override_frozen_labels_incorrectly():
    dataset = yaml.safe_load(
        Path("harness/datasets/decision_long_tail_cases.yaml").read_text(encoding="utf-8")
    )

    mismatches = []
    for case in dataset["cases"]:
        accepted_slots = {}
        for prior_turn in case["prior_turns"]:
            accepted_slots.update(prior_turn["accepted_slots"])
        result = analyze_intent_boundary(case["message"], accepted_slots)
        if result.outcome == "resolved" and result.intent != case["expected"]["intent"]:
            mismatches.append((case["id"], case["expected"]["intent"], result.intent))

    assert mismatches == []
