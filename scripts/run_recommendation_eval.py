from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from db.db_router import DatabaseRouter
from services.technician_recommendation_service import (
    RecommendationContext,
    TechnicianRecommendationService,
)


def run_evaluation(dataset_path: Path) -> dict[str, Any]:
    dataset_bytes = dataset_path.read_bytes()
    dataset = json.loads(dataset_bytes)
    with TemporaryDirectory(prefix="technician-recommendation-eval-") as temp_dir:
        db_path = Path(temp_dir) / "evaluation.db"
        db = DatabaseRouter(f"sqlite:///{db_path.as_posix()}")
        technician_ids = {
            item["name"]: db.technicians.add_technician(
                item["name"],
                item.get("gender"),
                item.get("strength"),
            )
            for item in dataset["technicians"]
        }
        service = TechnicianRecommendationService(db=db)
        case_results = [
            _run_case(
                case=case,
                case_index=index,
                service=service,
                db=db,
                technician_ids=technician_ids,
            )
            for index, case in enumerate(dataset["cases"], start=1)
        ]
        db.close()

    total = len(case_results)
    top1_hits = sum(result["top1_hit"] for result in case_results)
    recall_at_3_hits = sum(result["recall_at_3_hit"] for result in case_results)
    reason_consistent = sum(result["reason_consistent"] for result in case_results)
    covered = sum(result["top3_covered"] for result in case_results)
    availability_violations = sum(
        result["availability_violation_count"] for result in case_results
    )
    return {
        "dataset_version": dataset["dataset_version"],
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "case_count": total,
        "metrics": {
            "top1_accuracy": _ratio(top1_hits, total),
            "recall_at_3": _ratio(recall_at_3_hits, total),
            "availability_violation_count": availability_violations,
            "availability_safety_rate": _ratio(
                total - sum(
                    result["availability_violation_count"] > 0
                    for result in case_results
                ),
                total,
            ),
            "reason_consistency": _ratio(reason_consistent, total),
            "top3_coverage": _ratio(covered, total),
        },
        "cases": case_results,
    }


def _run_case(
    *,
    case: dict[str, Any],
    case_index: int,
    service: TechnicianRecommendationService,
    db: DatabaseRouter,
    technician_ids: dict[str, int],
) -> dict[str, Any]:
    user_id = f"eval_user_{case_index:03d}"
    for preference in case.get("preferences", []):
        for _ in range(preference.get("count", 1)):
            db.user_behavior.update_user_preference(
                user_id,
                preference["type"],
                preference["value"],
            )

    context_data = dict(case["context"])
    requested_date = context_data.get("date")
    requested_time = context_data.get("time_window")
    if requested_date and requested_time:
        start = datetime.strptime(
            f"{requested_date} {requested_time.split('-', maxsplit=1)[0]}",
            "%Y-%m-%d %H:%M",
        )
        for name in case.get("busy", []):
            db.technicians.add_schedule(
                technician_ids[name],
                start,
                start + timedelta(hours=1),
                "busy",
            )

    context = RecommendationContext(
        user_id=user_id,
        conversation_id=f"eval_conv_{case_index:03d}",
        **context_data,
    )
    result = service.recommend(context)
    names = [candidate["name"] for candidate in result["staff"]]
    expected_top1 = set(case["expected_top1"])
    busy_names = set(case.get("busy", []))
    availability_violations = [
        candidate["name"]
        for candidate in result["staff"]
        if candidate["name"] in busy_names
        or (
            requested_date
            and requested_time
            and (
                candidate["availability_verified"] is not True
                or candidate["available"] is not True
            )
        )
    ]
    stored = db.recommendations.get_run(result["recommendation_run_id"])
    top_candidate = stored["candidates"][0] if stored["candidates"] else None
    reason_consistent = bool(top_candidate) and _reasons_are_consistent(
        candidate=top_candidate,
        context=context_data,
        preferences=case.get("preferences", []),
        expected_codes=set(case.get("expected_reason_codes", [])),
    )
    return {
        "id": case["id"],
        "top1": names[0] if names else None,
        "top3": names,
        "top1_hit": bool(names and names[0] in expected_top1),
        "recall_at_3_hit": bool(expected_top1.intersection(names)),
        "availability_violation_count": len(availability_violations),
        "availability_violations": availability_violations,
        "reason_consistent": reason_consistent,
        "top3_covered": len(names) == 3,
    }


def _reasons_are_consistent(
    *,
    candidate: dict[str, Any],
    context: dict[str, Any],
    preferences: list[dict[str, Any]],
    expected_codes: set[str],
) -> bool:
    reason_codes = candidate["reason_codes"]
    codes = {reason["code"] for reason in reason_codes}
    if not expected_codes.issubset(codes):
        return False

    features = candidate["feature_snapshot"]
    for reason in reason_codes:
        code = reason["code"]
        evidence = reason["evidence"]
        if code == "service_match" and evidence not in features["services"]:
            return False
        if code == "gender_match" and not (
            evidence == features["gender"] == context.get("gender_preference")
        ):
            return False
        if code == "pressure_match" and not (
            evidence in features["pressure_styles"]
            and evidence == context.get("pressure_preference")
        ):
            return False
        if code == "explicit_staff_match" and not (
            evidence == candidate["technician_name"] == context.get("preferred_staff")
        ):
            return False
        if code == "learned_technician_preference":
            learned_names = {
                preference["value"]
                for preference in preferences
                if preference["type"] == "technician"
            }
            if candidate["technician_name"] not in learned_names:
                return False
        if code == "baseline_candidate" and len(reason_codes) != 1:
            return False
        if code == "constraint_gap" and not evidence:
            return False
        if code not in {
            "service_match",
            "gender_match",
            "pressure_match",
            "explicit_staff_match",
            "learned_technician_preference",
            "baseline_candidate",
            "constraint_gap",
        }:
            return False

    expected_score = min(
        1.0,
        0.1 + sum(float(reason["contribution"]) for reason in reason_codes),
    )
    return abs(candidate["score"] - expected_score) < 0.0001


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("harness/datasets/technician_recommendation_cases.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/technician-recommendation-report.json"),
    )
    args = parser.parse_args()
    report = run_evaluation(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
