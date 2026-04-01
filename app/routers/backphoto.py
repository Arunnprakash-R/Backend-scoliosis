from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, File, Form, Request, UploadFile

from app.core.config import get_settings
from app.schemas.analysis import BackPhotoAnalysisResponse
from app.schemas.common import RiskLevel
from app.utils.file_utils import build_temp_file_path, save_upload_file
from app.utils.validators import validate_image_file

router = APIRouter(prefix="/api/analyze", tags=["Analysis"])


@router.post("/backphoto", response_model=BackPhotoAnalysisResponse, summary="Analyze a back photo with the Roboflow ensemble")
async def analyze_backphoto(
    request: Request,
    background_tasks: BackgroundTasks,
    image: UploadFile = File(..., description="Cellphone back photo (JPG, PNG, WEBP, or BMP)"),
    session_id: str | None = Form(default=None),
) -> BackPhotoAnalysisResponse:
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

        roboflow_client = app_state.roboflow_client
        if roboflow_client is None:
            raise RuntimeError("Roboflow client is not initialized")

        result = await roboflow_client.analyze_backphoto(temp_path)
        risk_level = RiskLevel(result["risk_level"])
        response = BackPhotoAnalysisResponse(
            session_id=session_id,
            quantum_confidence_score=result["quantum_confidence_score"],
            risk_level=risk_level,
            message="Back Photo powered by Roboflow (Object Detection + Classification + Keypoint)",
            ensemble_score=result["ensemble_score"],
            asymmetry_score=result["asymmetry_score"],
            detected_label=result["detected_label"],
            model_results=result["model_results"],
            recommendations=result["recommendations"],
            source="backphoto",
        )

        await app_state.session_store.upsert_payload(session_id, "backphoto", response.model_dump())
        await app_state.session_store.upsert_payload(session_id, "quantum_confidence_score", response.quantum_confidence_score)
        await app_state.session_store.upsert_payload(session_id, "risk_level", response.risk_level.value)
        return response
    finally:
        temp_path.unlink(missing_ok=True)
