from fastapi.testclient import TestClient

from app.main import app


def test_health_banner() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "Roboflow Models: dgqy2, myka6, 7bemw" in body["model_banner"]
