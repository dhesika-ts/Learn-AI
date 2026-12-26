import os
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.config import (
    DATA_PATH,
    EXPERIMENT_NAME,
    MODEL_NAME,
    MODEL_PATH,
    PROJECT_ROOT,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_FEATURES = 10_000
NGRAM_RANGE = (1, 2)
CLASSIFIER_ALPHA = 1.0
MAX_ITER = 1_000
LATENCY_SAMPLE_SIZE = 200


def load_data(data_path: Path = DATA_PATH) -> tuple[pd.Series, pd.Series]:
    dataframe = pd.read_csv(data_path)
    required_columns = {"Ticket Description", "Ticket Priority"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    dataframe = dataframe[["Ticket Description", "Ticket Priority"]].dropna().copy()
    dataframe["text"] = dataframe["Ticket Description"].astype(str).str.strip()
    dataframe["priority"] = dataframe["Ticket Priority"].astype(str).str.strip().str.lower()
    dataframe = dataframe[dataframe["text"] != ""].drop_duplicates("text")
    dataframe["target"] = (dataframe["priority"] == "critical").astype(int)

    if dataframe["target"].nunique() != 2:
        raise ValueError("Training data must contain both critical and non-critical tickets.")

    return dataframe["text"], dataframe["target"]


def create_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=MAX_FEATURES,
                    ngram_range=NGRAM_RANGE,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    alpha=CLASSIFIER_ALPHA,
                    class_weight="balanced",
                    max_iter=MAX_ITER,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def measure_inference_latency(model: Pipeline, texts: pd.Series) -> tuple[float, float]:
    sample = texts.iloc[: min(len(texts), LATENCY_SAMPLE_SIZE)]
    for text in sample.iloc[: min(5, len(sample))]:
        model.predict_proba([text])

    timings_ms = []
    for text in sample:
        start = perf_counter()
        model.predict_proba([text])
        timings_ms.append((perf_counter() - start) * 1000)

    return float(np.percentile(timings_ms, 50)), float(np.percentile(timings_ms, 95))


def configure_tracking(tracking_uri: str | None = None) -> str:
    if tracking_uri is None:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri is None:
        tracking_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').resolve().as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return tracking_uri


def train_model(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    configure_tracking(tracking_uri)
    texts, targets = load_data(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        targets,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=targets,
    )

    model = create_model()
    with mlflow.start_run(run_name=MODEL_NAME):
        mlflow.set_tag("model.name", MODEL_NAME)
        mlflow.log_params(
            {
                "model_name": MODEL_NAME,
                "model_type": "TF-IDF + LogisticRegression",
                "tfidf_max_features": MAX_FEATURES,
                "tfidf_ngram_range": str(NGRAM_RANGE),
                "tfidf_sublinear_tf": True,
                "classifier_alpha": CLASSIFIER_ALPHA,
                "classifier_class_weight": "balanced",
                "classifier_max_iter": MAX_ITER,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "train_examples": len(x_train),
                "test_examples": len(x_test),
                "positive_class": "critical",
            }
        )

        training_start = perf_counter()
        model.fit(x_train, y_train)
        training_duration_seconds = perf_counter() - training_start

        predictions = model.predict(x_test)
        accuracy = float(accuracy_score(y_test, predictions))
        precision = float(precision_score(y_test, predictions, zero_division=0))
        recall = float(recall_score(y_test, predictions, zero_division=0))
        f1 = float(f1_score(y_test, predictions, zero_division=0))
        latency_p50_ms, latency_p95_ms = measure_inference_latency(model, x_test)

        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "training_duration_seconds": float(training_duration_seconds),
            "inference_latency_p50_ms": latency_p50_ms,
            "inference_latency_p95_ms": latency_p95_ms,
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(sk_model=model, name=MODEL_NAME)

        model_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = model_path.with_suffix(model_path.suffix + ".tmp")
        joblib.dump(model, temporary_path)
        temporary_path.replace(model_path)
        mlflow.log_artifact(str(model_path), artifact_path="serving")

    result = {
        "model_name": MODEL_NAME,
        "model_path": str(model_path),
        **metrics,
    }
    print("Training complete:")
    for name, value in result.items():
        print(f"{name}: {value}")
    return result


def main() -> None:
    train_model()


if __name__ == "__main__":
    main()
