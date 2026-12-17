
from fastapi.testclient import TestClient

from app.api import app


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict():
    data = {
        "Platform": "PS4",
        "Year_of_Release": 2015,
        "Genre": "Action",
        "Publisher": "Electronic Arts",
        "Developer": "EA Sports",
        "Rating": "E",
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result["predicted_Critic_Score"], float)
    assert result["model_version"] == "hgb_v1"


def test_metrics():
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "metrics" in response.json()
