from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import BaseResponse, SourcePath


class AnalyzeRequest(BaseModel):
    session_id: str | None = None


class BackPhotoAnalysisResponse(BaseResponse):
    source: SourcePath = SourcePath.backphoto
    session_id: str | None = None
    ensemble_score: float = Field(ge=0, le=100)
    asymmetry_score: float = Field(ge=0, le=100)
    detected_label: str
    model_results: dict[str, Any]
    recommendations: list[str]


class XRayAnalysisResponse(BaseResponse):
    source: SourcePath = SourcePath.xray
    session_id: str | None = None
    cobb_angle_degrees: float | None = None
    severity_classification: str
    model_results: dict[str, Any]
    clinical_summary: str
    recommendations: list[str]


class SessionResultsResponse(BaseModel):
    session_id: str
    survey: dict[str, Any] | None = None
    backphoto: dict[str, Any] | None = None
    xray: dict[str, Any] | None = None
    report_url: str | None = None
