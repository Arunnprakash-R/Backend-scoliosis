from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import RiskLevel


class SurveySubmission(BaseModel):
    age: int = Field(ge=1, le=120)
    gender: Literal["male", "female", "other", "prefer_not_to_say"]
    pain_level: int = Field(ge=0, le=10)
    family_history: bool = False
    shoulder_imbalance_observed: bool = False
    waist_asymmetry_observed: bool = False
    rib_prominence_observed: bool = False
    posture_concern: bool = False
    sports_participation: bool = False
    growth_spurt_recent: bool = False
    notes: str | None = Field(default=None, max_length=1000)


class SurveySessionResponse(BaseModel):
    session_id: str
    risk_level: RiskLevel
    survey_score: float = Field(ge=0, le=100)
    recommendation: str
