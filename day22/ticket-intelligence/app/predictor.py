from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from .config import MODEL_NAME, MODEL_PATH


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    model_name: str
    inference_latency_ms: float


class TicketPredictor:
    def __init__(self, model: Pipeline, model_name: str = MODEL_NAME) -> None:
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise TypeError("The saved classifier must support predict_proba and classes_.")
        self.model = model
        self.model_name = model_name

    @classmethod
    def load(
        cls,
        model_path: Path = MODEL_PATH,
        model_name: str = MODEL_NAME,
    ) -> "TicketPredictor":
        if not model_path.is_file():
            raise FileNotFoundError(f"Trained model not found: {model_path}")
        model = joblib.load(model_path)
        return cls(model, model_name)

    def predict(self, text: str) -> Prediction:
        start = perf_counter()
        probabilities = self.model.predict_proba([text])[0]
        latency_ms = (perf_counter() - start) * 1000

        predicted_index = int(np.argmax(probabilities))
        predicted_class = int(self.model.classes_[predicted_index])
        label = "Critical" if predicted_class == 1 else "Non-Critical"

        return Prediction(
            label=label,
            confidence=float(probabilities[predicted_index]),
            model_name=self.model_name,
            inference_latency_ms=latency_ms,
        )
