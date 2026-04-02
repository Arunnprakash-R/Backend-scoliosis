from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas.analysis import SessionResultsResponse

router = APIRouter(prefix="/api", tags=["Results"])


@router.get("/results/{session_id}", response_model=SessionResultsResponse, summary="Fetch the combined workflow results")
async def get_results(request: Request, session_id: str) -> SessionResultsResponse:
    session = await request.app.state.app_state.session_store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    payload = session.payload
    backphoto = payload.get("backphoto")
    xray = payload.get("xray")
    image_preview = payload.get("image_preview")
    if image_preview is None and isinstance(backphoto, dict):
        image_preview = backphoto.get("image_preview")
    if image_preview is None and isinstance(xray, dict):
        image_preview = xray.get("image_preview")
    return SessionResultsResponse(
        session_id=session_id,
        survey=payload.get("survey"),
        backphoto=backphoto,
        xray=xray,
        image_preview=image_preview,
        file_name=payload.get("file_name"),
        report_url=f"/api/report/download/{session_id}" if payload.get("report_path") else None,
    )
