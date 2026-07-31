from datetime import datetime

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import recommendation as recommendation_api
from db.db_router import DatabaseRouter
from services.technician_recommendation_service import (
    RecommendationContext,
    TechnicianRecommendationService,
)


def _build_service(tmp_path):
    db_path = tmp_path / "recommendations.db"
    db = DatabaseRouter(f"sqlite:///{db_path.as_posix()}")
    technicians = [
        ("张强", "男", "肩颈按摩，深层组织放松，重手法"),
        ("李娟", "女", "肩颈放松，舒缓轻柔"),
        ("孙丽", "女", "芳香精油按摩，舒缓情绪"),
        ("吴婷", "女", "足疗，力道适中"),
    ]
    technician_ids = {
        name: db.technicians.add_technician(name, gender, strength)
        for name, gender, strength in technicians
    }
    service = TechnicianRecommendationService(db=db)
    return db, service, technician_ids


def test_recommendation_hard_filters_busy_technician_and_returns_top_three(tmp_path):
    db, service, technician_ids = _build_service(tmp_path)
    db.technicians.add_schedule(
        technician_ids["张强"],
        datetime(2026, 8, 1, 15, 0),
        datetime(2026, 8, 1, 16, 0),
        "busy",
    )

    result = service.recommend(
        RecommendationContext(
            user_id="user_001",
            conversation_id="conv_001",
            service_type="肩颈放松",
            date="2026-08-01",
            time_window="15:00",
            pressure_preference="strong",
        )
    )

    assert len(result["staff"]) == 3
    assert "张强" not in {candidate["name"] for candidate in result["staff"]}
    assert [candidate["rank"] for candidate in result["staff"]] == [1, 2, 3]
    assert all(candidate["availability_verified"] is True for candidate in result["staff"])
    assert all(candidate["available"] is True for candidate in result["staff"])
    assert result["strategy_version"]
    assert result["recommendation_run_id"]


def test_recommendation_is_deterministic_explainable_and_persisted(tmp_path):
    db, service, _technician_ids = _build_service(tmp_path)
    db.user_behavior.update_user_preference("user_001", "technician", "孙丽")

    context = RecommendationContext(
        user_id="user_001",
        conversation_id="conv_001",
        service_type="精油按摩",
        gender_preference="女",
        pressure_preference="gentle",
    )
    first = service.recommend(context)
    second = service.recommend(context)

    assert [item["name"] for item in first["staff"]] == [
        item["name"] for item in second["staff"]
    ]
    assert first["staff"][0]["name"] == "孙丽"
    assert first["staff"][0]["score"] > first["staff"][1]["score"]
    assert {"service_match", "gender_match", "pressure_match", "learned_technician_preference"} <= {
        reason["code"] for reason in first["staff"][0]["reason_codes"]
    }
    assert first["staff"][0]["reasons"]
    assert first["staff"][0]["availability_verified"] is False

    stored = db.recommendations.get_run(first["recommendation_run_id"])
    assert stored["user_id"] == "user_001"
    assert stored["request_context"]["service_type"] == "精油按摩"
    assert len(stored["candidates"]) == 3
    assert stored["candidates"][0]["feature_snapshot"]["services"]


def test_record_selection_persists_outcome_and_updates_preference(tmp_path):
    db, service, _technician_ids = _build_service(tmp_path)
    result = service.recommend(
        RecommendationContext(
            user_id="user_001",
            conversation_id="conv_001",
            service_type="足疗",
        )
    )
    selected = result["staff"][0]

    outcome = service.record_selection(
        run_id=result["recommendation_run_id"],
        user_id="user_001",
        technician_id=selected["technician_id"],
    )

    assert outcome["outcome_type"] == "selected"
    assert outcome["selected_technician_id"] == selected["technician_id"]
    assert db.recommendations.get_run(result["recommendation_run_id"])["outcome"][
        "selected_technician_id"
    ] == selected["technician_id"]
    assert db.user_behavior.get_top_preferences("user_001", "technician", limit=1)[0][
        "preference_value"
    ] == selected["name"]


def test_selection_rejects_technician_not_exposed_in_run(tmp_path):
    _db, service, _technician_ids = _build_service(tmp_path)
    result = service.recommend(
        RecommendationContext(user_id="user_001", conversation_id="conv_001")
    )

    try:
        service.record_selection(
            run_id=result["recommendation_run_id"],
            user_id="user_001",
            technician_id=9999,
        )
    except ValueError as exc:
        assert "not part of recommendation run" in str(exc)
    else:
        raise AssertionError("Expected an unexposed technician to be rejected")


def test_selection_api_records_exposed_candidate(tmp_path, monkeypatch):
    _db, service, _technician_ids = _build_service(tmp_path)
    result = service.recommend(
        RecommendationContext(user_id="user_api", conversation_id="conv_api")
    )
    selected = result["staff"][1]
    monkeypatch.setattr(
        recommendation_api,
        "get_technician_recommendation_service",
        lambda: service,
    )
    app = FastAPI()
    app.include_router(recommendation_api.router)
    client = TestClient(app)

    response = client.post(
        f"/api/recommendations/{result['recommendation_run_id']}/selection",
        json={
            "user_id": "user_api",
            "technician_id": selected["technician_id"],
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "run_id": result["recommendation_run_id"],
        "selected_technician_id": selected["technician_id"],
        "outcome_type": "selected",
    }


def test_explicit_gender_is_a_candidate_filter_not_only_a_score_bonus(tmp_path):
    _db, service, _technician_ids = _build_service(tmp_path)

    result = service.recommend(
        RecommendationContext(
            user_id="user_gender",
            conversation_id="conv_gender",
            service_type="肩颈放松",
            gender_preference="女",
            pressure_preference="gentle",
        )
    )

    assert result["staff"]
    assert all(candidate["gender"] == "女" for candidate in result["staff"])


def test_default_initialization_bootstraps_fresh_technician_database(tmp_path):
    db_path = tmp_path / "fresh-recommendations.db"
    db = DatabaseRouter(f"sqlite:///{db_path.as_posix()}")
    service = TechnicianRecommendationService(
        db=db,
        initialize_defaults=True,
    )

    result = service.recommend(
        RecommendationContext(
            user_id="fresh_user",
            conversation_id="fresh_conversation",
        )
    )

    assert len(db.technicians.get_all_technicians()) == 10
    assert len(result["staff"]) == 3
    assert result["staff"][0]["name"] == "张伟"
