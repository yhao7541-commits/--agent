import json
from pathlib import Path

from scripts.run_recommendation_eval import run_evaluation


DATASET_PATH = Path("harness/datasets/technician_recommendation_cases.json")


def test_frozen_recommendation_dataset_contract():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    assert dataset["dataset_version"] == "technician-recommendation-v1"
    assert len(dataset["cases"]) == 30
    assert len({case["id"] for case in dataset["cases"]}) == 30
    assert all(case["expected_top1"] for case in dataset["cases"])


def test_recommendation_evaluation_meets_acceptance_thresholds():
    report = run_evaluation(DATASET_PATH)

    assert report["case_count"] == 30
    assert report["metrics"]["top1_accuracy"] >= 0.9
    assert report["metrics"]["recall_at_3"] >= 0.95
    assert report["metrics"]["availability_violation_count"] == 0
    assert report["metrics"]["reason_consistency"] == 1.0
    assert report["metrics"]["top3_coverage"] == 1.0
