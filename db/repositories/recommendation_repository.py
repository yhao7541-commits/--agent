from __future__ import annotations

from typing import Any

from ..base.session_manager import SessionManager
from ..models import (
    RecommendationCandidate,
    RecommendationOutcome,
    RecommendationRun,
)


class RecommendationRepository:
    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager

    def create_run(
        self,
        *,
        run_id: str,
        user_id: str,
        conversation_id: str,
        request_context: dict[str, Any],
        strategy_version: str,
        candidates: list[dict[str, Any]],
    ) -> str:
        with self.session_manager.session_scope() as session:
            run = RecommendationRun(
                id=run_id,
                user_id=user_id,
                conversation_id=conversation_id,
                request_context=request_context,
                strategy_version=strategy_version,
            )
            run.candidates = [
                RecommendationCandidate(
                    technician_id=candidate["technician_id"],
                    rank=candidate["rank"],
                    score=candidate["score"],
                    reasons=candidate["reasons"],
                    reason_codes=candidate["reason_codes"],
                    feature_snapshot=candidate["feature_snapshot"],
                    availability_snapshot=candidate["availability_snapshot"],
                )
                for candidate in candidates
            ]
            session.add(run)
        return run_id

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self.session_manager.session_scope() as session:
            run = session.get(RecommendationRun, run_id)
            if run is None:
                return None
            candidates = [
                {
                    "technician_id": candidate.technician_id,
                    "technician_name": candidate.technician.name,
                    "rank": candidate.rank,
                    "score": candidate.score,
                    "reasons": candidate.reasons,
                    "reason_codes": candidate.reason_codes,
                    "feature_snapshot": candidate.feature_snapshot,
                    "availability_snapshot": candidate.availability_snapshot,
                }
                for candidate in run.candidates
            ]
            outcome = None
            if run.outcome:
                outcome = {
                    "outcome_type": run.outcome.outcome_type,
                    "selected_technician_id": run.outcome.selected_technician_id,
                    "created_at": run.outcome.created_at,
                }
            return {
                "id": run.id,
                "user_id": run.user_id,
                "conversation_id": run.conversation_id,
                "request_context": run.request_context,
                "strategy_version": run.strategy_version,
                "created_at": run.created_at,
                "candidates": candidates,
                "outcome": outcome,
            }

    def create_outcome(
        self,
        *,
        run_id: str,
        selected_technician_id: int | None,
        outcome_type: str,
    ) -> dict[str, Any]:
        with self.session_manager.session_scope() as session:
            outcome = RecommendationOutcome(
                run_id=run_id,
                selected_technician_id=selected_technician_id,
                outcome_type=outcome_type,
            )
            session.add(outcome)
            session.flush()
            return {
                "id": outcome.id,
                "run_id": outcome.run_id,
                "selected_technician_id": outcome.selected_technician_id,
                "outcome_type": outcome.outcome_type,
            }
