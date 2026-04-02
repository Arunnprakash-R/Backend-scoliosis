from __future__ import annotations

from fastapi import APIRouter

from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health and branding banner")
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="Scoliosis Quantum-Hybrid Engine",
        version="v2.0",
        model_banner="Scoliosis Quantum-Hybrid Engine v2.0 | Roboflow Models: dgqy2, myka6, 7bemw",
    )
