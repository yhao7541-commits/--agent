from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from services.technician_recommendation_service import (
    get_technician_recommendation_service,
)


router = APIRouter(prefix="/api/recommendations", tags=["技师推荐"])


class RecommendationSelectionRequest(BaseModel):
    user_id: str
    technician_id: int


class RecommendationSelectionResponse(BaseModel):
    run_id: str
    selected_technician_id: int
    outcome_type: str


@router.post(
    "/{run_id}/selection",
    response_model=RecommendationSelectionResponse,
)
async def record_recommendation_selection(
    run_id: str,
    request: RecommendationSelectionRequest,
) -> RecommendationSelectionResponse:
    try:
        outcome = get_technician_recommendation_service().record_selection(
            run_id=run_id,
            user_id=request.user_id,
            technician_id=request.technician_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return RecommendationSelectionResponse(**outcome)
