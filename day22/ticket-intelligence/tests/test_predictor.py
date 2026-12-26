import numpy as np

from app.predictor import TicketPredictor


class StubModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        assert texts == ["Payment failed"]
        return np.array([[0.15, 0.85]])


def test_predictor_returns_probability_for_predicted_class() -> None:
    predictor = TicketPredictor(StubModel(), "test-model")

    prediction = predictor.predict("Payment failed")

    assert prediction.label == "Critical"
    assert prediction.confidence == 0.85
    assert prediction.model_name == "test-model"
    assert prediction.inference_latency_ms >= 0
