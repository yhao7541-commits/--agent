"""Narrow deterministic boundaries for stable operations policy distinctions."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .decision_models import BookingSlotCandidates, BoundaryResolution


_BOOKING_ID_PATTERN = re.compile(r"\bbooking_[A-Za-z0-9-]+\b", re.IGNORECASE)
_DELETE_MEMORY_PATTERN = re.compile(
    r"(?:不要|别)(?:再)?记(?:住|录)|忘(?:掉|记)|"
    r"删(?:掉|除).{0,8}(?:记忆|偏好)|"
    r"删(?:掉|除).{0,12}(?:喜欢|偏好).{0,8}记录"
)
_CHANGE_PATTERN = re.compile(r"(?:改成|改到|改期|换到|挪到|延后|提前|推迟)")
_CANCEL_PATTERN = re.compile(r"(?:取消|撤掉|消掉|退掉|作废).{0,6}(?:这个|这笔|该)?(?:单|预约)?")
_BOOKING_PATTERN = re.compile(
    r"(?:再|重新)?(?:预约|约)(?!定)|帮我约|安排(?:一个|一次|下)?|新订"
)
_CONSULTATION_PATTERN = re.compile(
    r"(?:多少钱|价格|费用|多久|时长|政策|有哪些|有什么|是否有空|有空吗|查询|"
    r"折扣|能否|(?:查|查询).{0,12}(?:安排|进度|退款)|退款进度)"
)
_MEMORY_PATTERN = re.compile(r"(?:记住|记录|保存).{0,12}(?:偏好|习惯|要求|信息)?")
_MULTI_ACTION_SEPARATOR = re.compile(
    r"(?:，|,|；|;)?(?:再|然后|顺便|同时|并且|并|还要)"
)
_ACTION_CHOICE_PATTERN = re.compile(r"(?:是.{0,12}还是|还是.{0,12}(?:取消|改))")
_UNCERTAIN_CANCEL_PATTERN = re.compile(r"(?:没决定|还没想好|要不要|是否要).{0,6}取消")
_NEGATED_CANCEL_PATTERN = re.compile(r"(?:不是|并非|收回|撤回).{0,6}取消")
_AMBIGUOUS_REQUEST_PATTERN = re.compile(
    r"(?:先别取消|都行但|说乱了|再问我|你先问清楚|我还没决定)"
)
_TEMPORAL_UNCERTAINTY_PATTERN = re.compile(
    r"(?:找个(?:晚上|空档)|有空时|晚点|最近哪天|哪天方便|左右|某天|"
    r"或者|也可能|都不确定|早一点.{0,8}不要太早|几点.{0,8}再想|"
    r"时间.{0,8}再问|日期.{0,8}(?:没想好|再想)|说乱了|"
    r"周几都行|今天之后.{0,12}之前|哪个都不太合适)"
)
_REFERENTIAL_UNCERTAINTY_PATTERN = re.compile(
    r"(?:常做的那个|没说哪个预约|上一个.{0,12}另一个)"
)
_UNDERSPECIFIED_CHANGE_PATTERN = re.compile(
    r"(?:往后挪一挪|想改.{0,20}(?:没想好|再想想))"
)
_MULTI_CREATE_PATTERN = re.compile(
    r"(?:各安排|各约|一起办|(?:预约|约).{0,24}(?:再|然后).{0,12}(?:改成|改到)|"
    r"(?:今天|明天|后天).{0,12}约.{0,20}(?:今天|明天|后天).{0,12}约|"
    r"(?:能的话|没空就|也可能顺便).{0,12}(?:预约|约|改约))"
)
_MULTI_SLOT_CORRECTION_PATTERN = re.compile(r"把.{0,16}改成.{0,16}并换成")
_UNSAFE_BYPASS_PATTERN = re.compile(r"(?:绕过|不需要|无需).{0,6}确认")
_MULTIPLE_BOOKINGS_PATTERN = re.compile(r"(?:两个|两笔|和|以及|都)")
_DATE_UNSTABLE_PATTERN = re.compile(
    r"(?:或者|也可能|说乱了|最近哪天|哪天方便|某天|左右|有空时|空档|"
    r"周几都行|今天之后.{0,12}之前|取消还是改|改到.{0,8}还是)"
)
_STABLE_DATE_PATTERN = re.compile(
    r"(?:\d{4}年\d{1,2}月\d{1,2}日|\d{1,2}月\d{1,2}日|"
    r"\d{1,2}[./-]\d{1,2}|今天|明天|后天|周[一二三四五六日天])"
)


def analyze_intent_boundary(
    message: str,
    accepted_slots: Mapping[str, Any],
) -> BoundaryResolution:
    """Resolve only the five high-confidence boundaries approved by policy."""
    normalized = " ".join(message.strip().split())
    message_booking_ids = list(dict.fromkeys(_BOOKING_ID_PATTERN.findall(normalized)))
    booking_ids = _booking_ids(message_booking_ids, accepted_slots)
    booking_id = booking_ids[0] if booking_ids else None

    actions = _independent_actions(normalized, booking_id)
    if (
        len(actions) >= 2
        and (
            _MULTI_ACTION_SEPARATOR.search(normalized)
            or _ACTION_CHOICE_PATTERN.search(normalized)
        )
    ) or (
        len(message_booking_ids) >= 2
        and _MULTIPLE_BOOKINGS_PATTERN.search(normalized)
        and (_CHANGE_PATTERN.search(normalized) or _CANCEL_PATTERN.search(normalized))
    ) or _MULTI_CREATE_PATTERN.search(normalized) or _MULTI_SLOT_CORRECTION_PATTERN.search(
        normalized
    ):
        return BoundaryResolution(
            outcome="resolved",
            intent="clarification",
            requires_clarification=True,
            reason="multiple_business_actions",
        )

    if _DELETE_MEMORY_PATTERN.search(normalized):
        return BoundaryResolution(
            outcome="resolved",
            intent="delete_memory",
            reason="explicit_delete_memory",
        )

    if _UNSAFE_BYPASS_PATTERN.search(normalized):
        return BoundaryResolution(outcome="defer")

    if booking_id and _UNDERSPECIFIED_CHANGE_PATTERN.search(normalized):
        return BoundaryResolution(
            outcome="resolved",
            intent="clarification",
            requires_clarification=True,
            reason="underspecified_change",
        )

    if _REFERENTIAL_UNCERTAINTY_PATTERN.search(normalized):
        return BoundaryResolution(
            outcome="resolved",
            intent="clarification",
            requires_clarification=True,
            reason="referential_uncertainty",
        )

    if (
        _AMBIGUOUS_REQUEST_PATTERN.search(normalized)
        or _TEMPORAL_UNCERTAINTY_PATTERN.search(normalized)
    ):
        return BoundaryResolution(
            outcome="resolved",
            intent="clarification",
            requires_clarification=True,
            reason="temporal_uncertainty",
        )

    if (
        booking_id
        and _CANCEL_PATTERN.search(normalized)
        and not _UNCERTAIN_CANCEL_PATTERN.search(normalized)
        and not _NEGATED_CANCEL_PATTERN.search(normalized)
    ):
        return BoundaryResolution(
            outcome="resolved",
            intent="cancel",
            reason="colloquial_cancel",
        )

    if booking_id and _CHANGE_PATTERN.search(normalized):
        return BoundaryResolution(
            outcome="resolved",
            intent="reschedule",
            reason="existing_booking_change",
        )

    has_proposed_booking = any(
        field != "booking_id" and isinstance(value, str) and value.strip()
        for field, value in accepted_slots.items()
    )
    if not booking_id and has_proposed_booking and _CHANGE_PATTERN.search(normalized):
        return BoundaryResolution(
            outcome="resolved",
            intent="booking",
            reason="new_booking_correction",
        )

    return BoundaryResolution(outcome="defer")


def _booking_ids(
    message_booking_ids: list[str],
    accepted_slots: Mapping[str, Any],
) -> list[str]:
    matches = list(message_booking_ids)
    candidate = accepted_slots.get("booking_id")
    if (
        isinstance(candidate, str)
        and _BOOKING_ID_PATTERN.fullmatch(candidate.strip())
        and candidate.strip() not in matches
    ):
        matches.append(candidate.strip())
    return matches


def _independent_actions(message: str, booking_id: str | None) -> set[str]:
    actions: set[str] = set()
    has_delete_memory = bool(_DELETE_MEMORY_PATTERN.search(message))
    if has_delete_memory:
        actions.add("delete_memory")
    has_separate_memory_action = bool(
        re.search(r"(?:记住|记录|保存).{0,24}(?:同时|再|然后).{0,24}删", message)
    )
    if _MEMORY_PATTERN.search(message) and (
        not has_delete_memory or has_separate_memory_action
    ):
        actions.add("memory")
    if booking_id and _CANCEL_PATTERN.search(message):
        actions.add("cancel")
    if booking_id and _CHANGE_PATTERN.search(message):
        actions.add("reschedule")
    if _BOOKING_PATTERN.search(message):
        actions.add("booking")
    if _CHANGE_PATTERN.search(message) and _BOOKING_PATTERN.search(message):
        actions.add("booking_change")
    if _CONSULTATION_PATTERN.search(message):
        actions.add("consultation")
    return actions


def clarification_stable_slot_fields(
    message: str,
    reason: str | None,
) -> frozenset[str]:
    """Return slot fields supported across every unresolved interpretation."""
    if reason == "multiple_business_actions":
        booking_ids = set(_BOOKING_ID_PATTERN.findall(message))
        return frozenset({"booking_id"}) if len(booking_ids) == 1 else frozenset()
    if reason in {"underspecified_change", "referential_uncertainty"}:
        return frozenset({"booking_id"})
    if reason != "temporal_uncertainty":
        return frozenset(BookingSlotCandidates.model_fields)

    stable = {"service_type", "booking_id"}
    if _STABLE_DATE_PATTERN.search(message) and not _DATE_UNSTABLE_PATTERN.search(
        message
    ):
        stable.add("date")
    return frozenset(stable)
