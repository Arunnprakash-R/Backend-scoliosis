from fastapi.testclient import TestClient

from app.main import app


def test_survey_submit_returns_session_id() -> None:
    client = TestClient(app)
    response = client.post(
        "/api/survey/submit",
        json={
            "age": 16,
            "gender": "female",
            "pain_level": 4,
            "family_history": True,
            "shoulder_imbalance_observed": True,
            "waist_asymmetry_observed": False,
            "rib_prominence_observed": False,
            "posture_concern": True,
            "sports_participation": False,
            "growth_spurt_recent": True,
            "notes": "Demo survey",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"]
    assert 0 <= body["survey_score"] <= 100
