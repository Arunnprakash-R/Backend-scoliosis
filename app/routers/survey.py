from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.common import RiskLevel
from app.schemas.survey import SurveySessionResponse, SurveySubmission

router = APIRouter(prefix="/api/survey", tags=["Survey"])


def _score_survey(submission: SurveySubmission) -> tuple[float, RiskLevel, str]:
    score = 8.0
    score += min(submission.age / 3.0, 18.0)
    score += submission.pain_level * 4.0
    score += 12.0 if submission.family_history else 0.0
    score += 8.0 if submission.shoulder_imbalance_observed else 0.0
    score += 8.0 if submission.waist_asymmetry_observed else 0.0
    score += 8.0 if submission.rib_prominence_observed else 0.0
    score += 6.0 if submission.posture_concern else 0.0
    score += 4.0 if submission.growth_spurt_recent else 0.0
    score += 4.0 if submission.sports_participation else 0.0

    score = max(0.0, min(score, 100.0))
    if score >= 80:
        risk_level = RiskLevel.critical
        recommendation = "Urgent orthopedic review recommended. Consider imaging and clinical assessment promptly."
    elif score >= 60:
        risk_level = RiskLevel.high
        recommendation = "High-risk screening profile. Proceed to back photo and x-ray review if available."
    elif score >= 30:
        risk_level = RiskLevel.moderate
        recommendation = "Moderate screening risk. Monitor posture and complete imaging workflow for confirmation."
    else:
        risk_level = RiskLevel.low
        recommendation = "Low screening risk. Continue routine observation and re-screen if symptoms evolve."
    return round(score, 2), risk_level, recommendation


@router.post("/submit", response_model=SurveySessionResponse, summary="Submit a scoliosis screening survey")
async def submit_survey(request: Request, submission: SurveySubmission) -> SurveySessionResponse:
    app_state = request.app.state.app_state
    score, risk_level, recommendation = _score_survey(submission)
    session_record = await app_state.session_store.create(
        {
            "survey": submission.model_dump(),
            "survey_score": score,
            "risk_level": risk_level.value,
            "recommendation": recommendation,
        }
    )
    return SurveySessionResponse(
        session_id=session_record.session_id,
        risk_level=risk_level,
        survey_score=score,
        recommendation=recommendation,
    )
