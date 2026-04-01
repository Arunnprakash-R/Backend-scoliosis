from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    low = "low"
    moderate = "moderate"
    high = "high"
    critical = "critical"


class SourcePath(str, Enum):
    backphoto = "backphoto"
    xray = "xray"


class BaseResponse(BaseModel):
    quantum_confidence_score: float = Field(ge=0, le=100)
    risk_level: RiskLevel
    message: str
