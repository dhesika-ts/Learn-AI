from fastapi.testclient import TestClient

from app.main import app, get_predictor
from app.predictor import Prediction


class StubPredictor:
    def predict(self, text: str) -> Prediction:
        assert text == "Payment failed"
        return Prediction(
            label="Critical",
            confidence=0.91,
            model_name="test-model",
            inference_latency_ms=1.25,
        )


def test_predict_returns_label_confidence_and_latency() -> None:
    app.dependency_overrides[get_predictor] = lambda: StubPredictor()
    try:
        with TestClient(app) as client:
            response = client.post("/predict", json={"text": "  Payment failed  "})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "label": "Critical",
        "confidence": 0.91,
        "model_name": "test-model",
        "inference_latency_ms": 1.25,
    }


def test_predict_rejects_blank_text() -> None:
    app.dependency_overrides[get_predictor] = lambda: StubPredictor()
    try:
        with TestClient(app) as client:
            response = client.post("/predict", json={"text": "   "})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
