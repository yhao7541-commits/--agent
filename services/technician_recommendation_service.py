from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from threading import Lock
from typing import Any
from uuid import uuid4

from db.db_router import DatabaseRouter


STRATEGY_VERSION = "technician-recommendation-v1"

_SERVICE_FEATURES = {
    "肩颈放松": ("肩颈", "颈椎", "肩部"),
    "推拿": ("推拿", "中医", "经络"),
    "精油按摩": ("精油", "芳香", "芳疗"),
    "足疗": ("足疗", "足底", "脚部"),
    "头部按摩": ("头部", "助眠"),
    "全身按摩": ("全身", "泰式"),
    "按摩": ("按摩", "深层组织", "肌肉放松"),
}
_PRESSURE_FEATURES = {
    "strong": ("力气大", "重手法", "深层", "扎实"),
    "gentle": ("轻柔", "细腻", "舒缓", "精油"),
    "medium": ("适中",),
}
_PRESSURE_LABELS = {
    "strong": "偏强力道",
    "gentle": "轻柔舒缓",
    "medium": "适中力道",
}


@dataclass(frozen=True)
class RecommendationContext:
    user_id: str
    conversation_id: str
    service_type: str | None = None
    date: str | None = None
    time_window: str | None = None
    preferred_staff: str | None = None
    gender_preference: str | None = None
    pressure_preference: str | None = None


class TechnicianRecommendationService:
    def __init__(
        self,
        db: DatabaseRouter | None = None,
        *,
        initialize_defaults: bool | None = None,
    ):
        self.db = db or DatabaseRouter()
        should_initialize = db is None if initialize_defaults is None else initialize_defaults
        if should_initialize:
            from services.technician_service import TechnicianService

            TechnicianService(db=self.db).initialize_default_technicians()

    def recommend(
        self,
        context: RecommendationContext,
        *,
        top_k: int = 3,
    ) -> dict[str, Any]:
        slot = _parse_requested_slot(context.date, context.time_window)
        preferences = self.db.user_behavior.get_user_preferences(context.user_id)
        candidates = []
        for technician in self.db.technicians.get_all_technicians():
            if (
                context.gender_preference
                and technician.get("gender") != context.gender_preference
            ):
                continue
            availability = self._availability_snapshot(technician["id"], slot)
            if availability["availability_verified"] and not availability["available"]:
                continue
            features = _derive_features(technician)
            score, reasons, reason_codes = _score_candidate(
                technician=technician,
                features=features,
                context=context,
                preferences=preferences,
            )
            candidates.append(
                {
                    "technician_id": technician["id"],
                    "name": technician["name"],
                    "gender": technician.get("gender"),
                    "strength": technician.get("strength"),
                    "score": score,
                    "reasons": reasons,
                    "reason_codes": reason_codes,
                    "feature_snapshot": features,
                    "availability_snapshot": availability,
                }
            )

        candidates.sort(key=lambda item: (-item["score"], item["technician_id"]))
        ranked = candidates[: max(0, top_k)]
        for rank, candidate in enumerate(ranked, start=1):
            candidate["rank"] = rank

        run_id = str(uuid4())
        self.db.recommendations.create_run(
            run_id=run_id,
            user_id=context.user_id,
            conversation_id=context.conversation_id,
            request_context=asdict(context),
            strategy_version=STRATEGY_VERSION,
            candidates=ranked,
        )
        return {
            "recommendation_run_id": run_id,
            "strategy_version": STRATEGY_VERSION,
            "staff": [_public_candidate(candidate) for candidate in ranked],
        }

    def record_selection(
        self,
        *,
        run_id: str,
        user_id: str,
        technician_id: int,
    ) -> dict[str, Any]:
        run = self.db.recommendations.get_run(run_id)
        if run is None:
            raise ValueError("recommendation run not found")
        if run["user_id"] != user_id:
            raise ValueError("recommendation run does not belong to user")
        exposed_ids = {candidate["technician_id"] for candidate in run["candidates"]}
        if technician_id not in exposed_ids:
            raise ValueError("technician is not part of recommendation run")
        if run["outcome"] is not None:
            raise ValueError("recommendation outcome already recorded")

        technician = self.db.technicians.get_technician_by_id(technician_id)
        outcome = self.db.recommendations.create_outcome(
            run_id=run_id,
            selected_technician_id=technician_id,
            outcome_type="selected",
        )
        self.db.user_behavior.update_user_preference(
            user_id,
            "technician",
            technician["name"],
        )
        self.db.user_behavior.record_behavior(
            user_id=user_id,
            action_type="recommendation_selection",
            action_data={"recommendation_run_id": run_id},
            technician_id=technician_id,
            session_id=run["conversation_id"],
        )
        return outcome

    def _availability_snapshot(
        self,
        technician_id: int,
        slot: tuple[datetime, datetime] | None,
    ) -> dict[str, Any]:
        if slot is None:
            return {
                "availability_verified": False,
                "available": None,
                "requested_start": None,
                "requested_end": None,
            }
        start_time, end_time = slot
        available = self.db.technicians.is_technician_available(
            technician_id,
            start_time,
            end_time,
        )
        return {
            "availability_verified": True,
            "available": available,
            "requested_start": start_time.isoformat(),
            "requested_end": end_time.isoformat(),
        }


def _parse_requested_slot(
    requested_date: str | None,
    time_window: str | None,
) -> tuple[datetime, datetime] | None:
    if not requested_date or not time_window:
        return None
    date_value = datetime.strptime(requested_date, "%Y-%m-%d").date()
    window_parts = [part.strip() for part in time_window.split("-", maxsplit=1)]
    start_clock = datetime.strptime(window_parts[0], "%H:%M").time()
    start = datetime.combine(date_value, start_clock)
    if len(window_parts) == 2:
        end_clock = datetime.strptime(window_parts[1], "%H:%M").time()
        end = datetime.combine(date_value, end_clock)
        if end <= start:
            end += timedelta(days=1)
    else:
        end = start + timedelta(hours=1)
    return start, end


def _derive_features(technician: dict[str, Any]) -> dict[str, Any]:
    strength = technician.get("strength") or ""
    services = [
        service
        for service, keywords in _SERVICE_FEATURES.items()
        if any(keyword in strength for keyword in keywords)
    ]
    pressures = [
        pressure
        for pressure, keywords in _PRESSURE_FEATURES.items()
        if any(keyword in strength for keyword in keywords)
    ]
    return {
        "services": services or ["按摩"],
        "pressure_styles": pressures or ["medium"],
        "gender": technician.get("gender"),
        "source_strength": strength,
    }


def _canonical_service(service_type: str | None) -> str | None:
    if not service_type:
        return None
    for service, keywords in _SERVICE_FEATURES.items():
        if service in service_type or any(keyword in service_type for keyword in keywords):
            return service
    return service_type


def _normalized_pressure(pressure: str | None) -> str | None:
    if not pressure:
        return None
    lowered = pressure.lower()
    aliases = {
        "strong": ("strong", "重", "大力", "深层"),
        "gentle": ("gentle", "轻", "柔", "舒缓"),
        "medium": ("medium", "适中", "中等"),
    }
    for canonical, values in aliases.items():
        if any(value in lowered for value in values):
            return canonical
    return lowered


def _score_candidate(
    *,
    technician: dict[str, Any],
    features: dict[str, Any],
    context: RecommendationContext,
    preferences: list[dict[str, Any]],
) -> tuple[float, list[str], list[dict[str, Any]]]:
    score = 0.1
    reasons: list[str] = []
    reason_codes: list[dict[str, Any]] = []

    def add_reason(code: str, contribution: float, explanation: str, evidence: Any) -> None:
        nonlocal score
        score += contribution
        reasons.append(explanation)
        reason_codes.append(
            {
                "code": code,
                "contribution": contribution,
                "evidence": evidence,
            }
        )

    service = _canonical_service(context.service_type)
    if service and service in features["services"]:
        add_reason("service_match", 0.35, f"擅长{service}", service)

    if context.preferred_staff and context.preferred_staff == technician["name"]:
        add_reason(
            "explicit_staff_match",
            0.45,
            "符合本次指定技师",
            context.preferred_staff,
        )

    gender = context.gender_preference
    if gender and technician.get("gender") == gender:
        add_reason("gender_match", 0.1, f"符合{gender}技师偏好", gender)

    pressure = _normalized_pressure(context.pressure_preference)
    if pressure and pressure in features["pressure_styles"]:
        add_reason(
            "pressure_match",
            0.15,
            f"手法偏{_PRESSURE_LABELS.get(pressure, pressure)}",
            pressure,
        )

    learned_staff = {
        item["preference_value"]: item["confidence_score"]
        for item in preferences
        if item["preference_type"] == "technician"
    }
    if technician["name"] in learned_staff:
        confidence = learned_staff[technician["name"]]
        contribution = min(0.25, 0.05 * confidence)
        add_reason(
            "learned_technician_preference",
            contribution,
            "符合历史技师偏好",
            {"name": technician["name"], "confidence": confidence},
        )

    gaps = _candidate_gaps(technician, features, context)
    if not reasons:
        reasons.append("当前条件下的基础候选")
        reason_codes.append(
            {
                "code": "baseline_candidate",
                "contribution": 0.0,
                "evidence": "technician_active",
            }
        )
    if gaps:
        reasons.append(f"未完全匹配：{'、'.join(gaps)}")
        reason_codes.append(
            {
                "code": "constraint_gap",
                "contribution": 0.0,
                "evidence": gaps,
            }
        )
    return round(min(score, 1.0), 4), reasons, reason_codes


def _candidate_gaps(
    technician: dict[str, Any],
    features: dict[str, Any],
    context: RecommendationContext,
) -> list[str]:
    gaps = []
    service = _canonical_service(context.service_type)
    if service and service not in features["services"]:
        gaps.append(service)
    pressure = _normalized_pressure(context.pressure_preference)
    if pressure and pressure not in features["pressure_styles"]:
        gaps.append(_PRESSURE_LABELS.get(pressure, pressure))
    if context.preferred_staff and context.preferred_staff != technician["name"]:
        gaps.append(f"指定技师{context.preferred_staff}")
    return gaps


def _public_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    availability = candidate["availability_snapshot"]
    gaps = next(
        (
            reason["evidence"]
            for reason in candidate["reason_codes"]
            if reason["code"] == "constraint_gap"
        ),
        [],
    )
    return {
        "id": f"staff_{candidate['technician_id']:03d}",
        "technician_id": candidate["technician_id"],
        "name": candidate["name"],
        "gender": candidate["gender"],
        "strength": candidate["strength"],
        "rank": candidate["rank"],
        "score": candidate["score"],
        "reasons": candidate["reasons"],
        "reason_codes": candidate["reason_codes"],
        "specialties": candidate["feature_snapshot"]["services"],
        "available": availability["available"],
        "availability_verified": availability["availability_verified"],
        "meets_all_preferences": not gaps,
        "unmet_preferences": gaps,
    }


_default_service: TechnicianRecommendationService | None = None
_service_lock = Lock()


def get_technician_recommendation_service() -> TechnicianRecommendationService:
    global _default_service
    if _default_service is None:
        with _service_lock:
            if _default_service is None:
                _default_service = TechnicianRecommendationService()
    return _default_service
