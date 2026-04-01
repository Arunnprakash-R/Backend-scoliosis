from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, File, Form, Request, UploadFile

from app.core.config import get_settings
from app.schemas.analysis import XRayAnalysisResponse
from app.schemas.common import RiskLevel
from app.utils.file_utils import build_temp_file_path, save_upload_file
from app.utils.validators import validate_image_file

router = APIRouter(prefix="/api/analyze", tags=["Analysis"])


@router.post("/xray", response_model=XRayAnalysisResponse, summary="Analyze an x-ray with the custom quantum-hybrid model")
async def analyze_xray(
    request: Request,
    background_tasks: BackgroundTasks,
    image: UploadFile = File(..., description="Clinical x-ray image"),
    session_id: str | None = Form(default=None),
) -> XRayAnalysisResponse:
    settings = get_settings()
    app_state = request.app.state.app_state
    if session_id is None:
        session_record = await app_state.session_store.create({})
        session_id = session_record.session_id

    temp_path = build_temp_file_path(settings.temp_dir, image.filename)
    try:
        await save_upload_file(image, temp_path)
        background_tasks.add_task(temp_path.unlink, missing_ok=True)
        validate_image_file(temp_path, settings.max_upload_size_mb)

        xray_service = app_state.xray_service
        if xray_service is None:
            raise RuntimeError("X-ray service is not initialized")

        result = await xray_service.analyze(temp_path, session_id=session_id)
        risk_level = RiskLevel(result["risk_level"])
        response = XRayAnalysisResponse(
            session_id=session_id,
            quantum_confidence_score=result["quantum_confidence_score"],
            risk_level=risk_level,
            message="X-ray powered by Custom Quantum-Hybrid Deep Learning Model",
            cobb_angle_degrees=result.get("cobb_angle_degrees"),
            severity_classification=result["severity_classification"],
            model_results=result["model_results"],
            clinical_summary=result["clinical_summary"],
            recommendations=result["recommendations"],
            source="xray",
        )

        await app_state.session_store.upsert_payload(session_id, "xray", response.model_dump())
        await app_state.session_store.upsert_payload(session_id, "quantum_confidence_score", response.quantum_confidence_score)
        await app_state.session_store.upsert_payload(session_id, "risk_level", response.risk_level.value)
        return response
    finally:
        temp_path.unlink(missing_ok=True)
