from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import BaseResponse, SourcePath


class AnalyzeRequest(BaseModel):
    session_id: str | None = None


class CobbAngleDetail(BaseModel):
    value: float = Field(ge=0)
    confidence: float = Field(ge=0, le=100)
    curve_location: str
    measurement_notes: str


class SeverityDetail(BaseModel):
    level: str
    risk_category: str
    classification_reason: str


class FindingItem(BaseModel):
    category: str
    description: str


class RecommendationItem(BaseModel):
    id: int
    title: str
    description: str


class BackPhotoAnalysisResponse(BaseResponse):
    source: SourcePath = SourcePath.backphoto
    session_id: str | None = None
    file_name: str | None = None
    image_preview: str | None = None
    spine_curve_points: list[dict[str, float]] | None = None
    cobb_angle_degrees: float | None = None
    cobb_angle: CobbAngleDetail | None = None
    ensemble_score: float = Field(ge=0, le=100)
    asymmetry_score: float = Field(ge=0, le=100)
    detected_label: str
    model_results: dict[str, Any]
    recommendations: list[str]
    exercise_tips: list[str] | None = None


class XRayAnalysisResponse(BaseResponse):
    source: SourcePath = SourcePath.xray
    session_id: str | None = None
    file_name: str | None = None
    image_preview: str | None = None
    spine_curve_points: list[dict[str, float]] | None = None
    cobb_angle_degrees: float | None = None
    severity_classification: str
    model_results: dict[str, Any]
    clinical_summary: str
    recommendations: list[str]
    cobb_angle: CobbAngleDetail | None = None
    severity: SeverityDetail | None = None
    detection_score: float | None = Field(default=None, ge=0, le=100)
    key_findings: list[FindingItem] | None = None
    structured_recommendations: list[RecommendationItem] | None = None
    exercise_tips: list[str] | None = None


class SessionResultsResponse(BaseModel):
    session_id: str
    survey: dict[str, Any] | None = None
    backphoto: dict[str, Any] | None = None
    xray: dict[str, Any] | None = None
    image_preview: str | None = None
    file_name: str | None = None
    report_url: str | None = None
