from __future__ import annotations

from pydantic import BaseModel


def search_services(arguments: BaseModel, context) -> dict:
    query = getattr(arguments, "query", "")
    services = [
        {
            "name": "肩颈放松",
            "duration_minutes": 60,
            "price": "门店价目表为准",
        },
        {
            "name": "推拿",
            "duration_minutes": 90,
            "price": "门店价目表为准",
        },
    ]
    if query:
        services = [service for service in services if query in service["name"]] or services
    return {"services": services}


def check_schedule(arguments: BaseModel, context) -> dict:
    if getattr(arguments, "time_window", "") == "17:00":
        return {
            "available": False,
            "alternatives": ["16:00", "18:00"],
        }
    return {
        "available": True,
        "alternatives": [],
    }


def find_available_staff(arguments: BaseModel, context) -> dict:
    from services.technician_recommendation_service import (
        RecommendationContext,
        get_technician_recommendation_service,
    )

    recommendation_context = RecommendationContext(
        user_id=context.user_id,
        conversation_id=context.conversation_id,
        service_type=getattr(arguments, "service_type", None),
        date=getattr(arguments, "date", None),
        time_window=getattr(arguments, "time_window", None),
        preferred_staff=getattr(arguments, "preferred_staff", None),
        gender_preference=getattr(arguments, "gender_preference", None),
        pressure_preference=getattr(arguments, "pressure_preference", None),
    )
    return get_technician_recommendation_service().recommend(recommendation_context)


def create_booking(arguments: BaseModel, context) -> dict:
    booking_id = f"booking_{context.trace_id[:8]}"
    return {"booking_id": booking_id, "status": "confirmed"}


def reschedule_booking(arguments: BaseModel, context) -> dict:
    booking_id = getattr(arguments, "booking_id", f"booking_{context.trace_id[:8]}")
    return {"booking_id": booking_id, "status": "rescheduled"}


def cancel_booking(arguments: BaseModel, context) -> dict:
    booking_id = getattr(arguments, "booking_id", f"booking_{context.trace_id[:8]}")
    return {"booking_id": booking_id, "status": "cancelled"}
