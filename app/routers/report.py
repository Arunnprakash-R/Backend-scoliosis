from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.schemas.report import ReportGenerateRequest, ReportGenerateResponse
from app.services.report_generator import ReportGenerator

router = APIRouter(prefix="/api/report", tags=["Report"])


def _assemble_report_payload(session_id: str, session_payload: dict[str, object]) -> dict[str, object]:
    survey = session_payload.get("survey")
    backphoto = session_payload.get("backphoto")
    xray = session_payload.get("xray")
    risk_level = session_payload.get("risk_level", "low")
    quantum_confidence = float(session_payload.get("quantum_confidence_score", 0.0))

    model_trace = []
    if backphoto:
        model_trace.extend(
            [
                "Back Photo: Roboflow Object Detection (dgqy2)",
                "Back Photo: Roboflow Classification (myka6)",
                "Back Photo: Roboflow Keypoint Detection (7bemw)",
            ]
        )
    if xray:
        model_trace.append("X-ray: Custom quantum-hybrid deep learning model")

    clinical_summary = (
        xray.get("clinical_summary") if isinstance(xray, dict) else None
    ) or (
        backphoto.get("message") if isinstance(backphoto, dict) else None
    ) or "Session summary generated from the Scoliosis screening workflow."

    recommendations: list[str] = []
    if isinstance(backphoto, dict):
        recommendations.extend(backphoto.get("recommendations", []))
    if isinstance(xray, dict):
        recommendations.extend(xray.get("recommendations", []))
    if not recommendations:
        recommendations = ["Complete the full screening workflow for stronger clinical guidance."]

    return {
        "session_id": session_id,
        "title": "Scoliosis Quantum-Hybrid Scoliosis Report",
        "risk_level": risk_level,
        "survey_score": session_payload.get("survey_score", 0.0),
        "screening_recommendation": session_payload.get("recommendation", ""),
        "quantum_confidence_score": quantum_confidence,
        "clinical_summary": clinical_summary,
        "recommendations": recommendations,
        "model_trace": model_trace,
        "backphoto": backphoto or {},
        "xray": xray or {},
        "survey": survey or {},
        "tamil_note": "இந்த அறிக்கை மருத்துவ ஆலோசனைக்கு மாற்றாக இல்லை. தகுந்த மருத்துவரை அணுகவும்.",
    }


@router.post("/generate", response_model=ReportGenerateResponse, summary="Generate a premium PDF report")
async def generate_report(request: Request, payload: ReportGenerateRequest) -> ReportGenerateResponse:
    settings = get_settings()
    app_state = request.app.state.app_state
    session = await app_state.session_store.get(payload.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    report_payload = _assemble_report_payload(payload.session_id, session.payload)
    report_payload["title"] = payload.title
    report_path = settings.report_output_dir / f"scoliosis-report-{payload.session_id}.pdf"
    report_generator: ReportGenerator = request.app.state.report_generator
    pages = report_generator.build_pdf(report_path, report_payload, include_tamil=payload.include_tamil)
    await app_state.session_store.upsert_payload(payload.session_id, "report_path", str(report_path))
    return ReportGenerateResponse(
        session_id=payload.session_id,
        filename=report_path.name,
        download_url=f"/api/report/download/{payload.session_id}",
        pages=pages,
    )


@router.get("/download/{session_id}", summary="Download the generated PDF report")
async def download_report(request: Request, session_id: str):
    settings = get_settings()
    session = await request.app.state.app_state.session_store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    report_path_value = session.payload.get("report_path")
    if not report_path_value:
        report_path = settings.report_output_dir / f"scoliosis-report-{session_id}.pdf"
    else:
        report_path = Path(str(report_path_value))

    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report has not been generated yet")
    return FileResponse(
        path=report_path,
        media_type="application/pdf",
        filename=report_path.name,
    )
