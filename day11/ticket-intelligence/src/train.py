"""Train and compare text-classification baselines.

Run from this project directory:
    python -m src.train

The only model input is Ticket Description. Ticket Priority is used only to
create the target label; all other source columns are deliberately ignored.
"""

from __future__ import annotations

import json
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    fbeta_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.csv"
THRESHOLD_PATH = ARTIFACTS_DIR / "threshold_comparison.csv"

TEXT_COLUMN = "Ticket Description"
PRIORITY_COLUMN = "Ticket Priority"
RANDOM_STATE = 42
TEST_FRACTION = 0.15
VALIDATION_FRACTION = 0.15


@dataclass(frozen=True)
class Experiment:
    """One reproducible model/vectorizer setting for the comparison table."""

    name: str
    c: float = 1.0
    ngram_range: tuple[int, int] = (1, 1)
    max_features: int | None = None
    class_weight: str | None = None
    classifier: str = "logistic_regression"


EXPERIMENTS = (
    Experiment("lr_c_0_01", c=0.01),
    Experiment("lr_c_0_1", c=0.1),
    Experiment("lr_c_1", c=1.0),
    Experiment("lr_c_10", c=10.0),
    Experiment("lr_c_100", c=100.0),
    Experiment("lr_unigrams", ngram_range=(1, 1)),
    Experiment("lr_unigrams_bigrams", ngram_range=(1, 2)),
    Experiment("lr_max_features_5000", max_features=5000),
    Experiment("lr_balanced", class_weight="balanced"),
    Experiment("lightgbm_baseline", classifier="lightgbm"),
)


def load_dataset(path: Path = DATA_PATH) -> tuple[pd.Series, pd.Series]:
    """Read the Kaggle CSV, remove ambiguous duplicate text, and build y."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See the download and column "
            "instructions in README.md."
        )

    frame = pd.read_csv(path)
    missing_columns = {TEXT_COLUMN, PRIORITY_COLUMN} - set(frame.columns)
    if missing_columns:
        expected = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {expected}")

    frame = frame[[TEXT_COLUMN, PRIORITY_COLUMN]].dropna().copy()
    frame[TEXT_COLUMN] = frame[TEXT_COLUMN].astype(str).str.strip()
    frame[PRIORITY_COLUMN] = (
        frame[PRIORITY_COLUMN].astype(str).str.strip().str.casefold()
    )
    frame = frame.loc[
        frame[TEXT_COLUMN].ne("") & frame[PRIORITY_COLUMN].ne("")
    ].copy()
    frame["target"] = frame[PRIORITY_COLUMN].eq("critical").astype(int)

    # Exact duplicate descriptions should not appear in both train and test.
    # Drop every copy of a description if the source assigns conflicting labels.
    frame["_normalized_text"] = (
        frame[TEXT_COLUMN].str.casefold().str.replace(r"\s+", " ", regex=True)
    )
    conflicting = frame.groupby("_normalized_text")["target"].nunique()
    conflicting_text = set(conflicting[conflicting > 1].index)
    frame = frame.loc[~frame["_normalized_text"].isin(conflicting_text)]
    frame = frame.drop_duplicates("_normalized_text").reset_index(drop=True)

    if frame["target"].nunique() != 2:
        raise ValueError(
            "The cleaned data must contain both critical and non-critical "
            "tickets. Check the Ticket Priority values and dataset version."
        )

    return frame[TEXT_COLUMN].rename("description"), frame["target"].rename("is_critical")


def split_dataset(
    descriptions: pd.Series, labels: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create reproducible train/validation/test partitions (70/15/15)."""
    remainder_fraction = TEST_FRACTION + VALIDATION_FRACTION
    x_train, x_remainder, y_train, y_remainder = train_test_split(
        descriptions,
        labels,
        test_size=remainder_fraction,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    test_share_of_remainder = TEST_FRACTION / remainder_fraction
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_remainder,
        y_remainder,
        test_size=test_share_of_remainder,
        random_state=RANDOM_STATE,
        stratify=y_remainder,
    )
    return x_train, x_validation, x_test, y_train, y_validation, y_test


def build_pipeline(experiment: Experiment) -> Pipeline:
    """Create the TF-IDF + classifier pipeline for one experiment."""
    if experiment.classifier == "lightgbm":
        from lightgbm import LGBMClassifier

        classifier: Any = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=RANDOM_STATE,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
    else:
        classifier = LogisticRegression(
            C=experiment.c,
            class_weight=experiment.class_weight,
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=experiment.ngram_range,
                    max_features=experiment.max_features,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def positive_probabilities(model: Pipeline, descriptions: pd.Series) -> np.ndarray:
    """Return P(critical), locating class 1 explicitly rather than assuming order."""
    classifier = model.named_steps["classifier"]
    positive_index = list(classifier.classes_).index(1)
    return model.predict_proba(descriptions)[:, positive_index]


def validation_metrics(
    labels: pd.Series, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    predictions = probabilities >= threshold
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(labels, probabilities)),
    }


def compare_thresholds(
    labels: pd.Series, probabilities: np.ndarray
) -> pd.DataFrame:
    """Compare decision thresholds on validation probabilities only."""
    rows = []
    for threshold in np.round(np.arange(0.05, 1.0, 0.05), 2):
        predictions = probabilities >= threshold
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(
                    precision_score(labels, predictions, zero_division=0)
                ),
                "recall": float(recall_score(labels, predictions, zero_division=0)),
                "f1": float(f1_score(labels, predictions, zero_division=0)),
                "f2": float(fbeta_score(labels, predictions, beta=2, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def experiment_parameters(experiment: Experiment) -> dict[str, str | float | int]:
    return {
        "classifier": experiment.classifier,
        "c": experiment.c,
        "ngram_range": str(experiment.ngram_range),
        "max_features": experiment.max_features or "unlimited",
        "class_weight": experiment.class_weight or "none",
        "random_state": RANDOM_STATE,
    }


def main() -> None:
    descriptions, labels = load_dataset()
    dataset_sha256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    (
        x_train,
        x_validation,
        _x_test,
        y_train,
        y_validation,
        _y_test,
    ) = split_dataset(descriptions, labels)
    print(
        f"Rows: {len(descriptions):,}; critical: {int(labels.sum()):,}; "
        f"train/validation/test: {len(x_train):,}/"
        f"{len(x_validation):,}/{len(descriptions) - len(x_train) - len(x_validation):,}"
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    tracking_database = (PROJECT_ROOT / "mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{tracking_database}")
    mlflow.set_experiment("critical-ticket-baseline")

    results: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}
    for experiment in EXPERIMENTS:
        model = build_pipeline(experiment)
        started = time.perf_counter()
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - started

        probabilities = positive_probabilities(model, x_validation)
        metrics = validation_metrics(y_validation, probabilities)
        record = {
            "experiment": experiment.name,
            **experiment_parameters(experiment),
            **{f"validation_{key}": value for key, value in metrics.items()},
            "training_seconds": training_seconds,
        }
        results.append(record)
        trained_models[experiment.name] = model

        with mlflow.start_run(run_name=experiment.name):
            mlflow.log_params(experiment_parameters(experiment))
            mlflow.log_param("dataset_sha256", dataset_sha256)
            mlflow.log_metrics(
                {
                    f"validation_{key}": value
                    for key, value in metrics.items()
                }
            )
            mlflow.log_metric("training_seconds", training_seconds)
            trusted_types = None
            if experiment.classifier == "lightgbm":
                trusted_types = [
                    "collections.OrderedDict",
                    "lightgbm.basic.Booster",
                    "lightgbm.sklearn.LGBMClassifier",
                ]
            mlflow.sklearn.log_model(
                model, name="model", skops_trusted_types=trusted_types
            )
        print(
            f"{experiment.name}: validation AP="
            f"{metrics['average_precision']:.4f}, "
            f"recall@0.5={metrics['recall']:.4f}"
        )

    comparison = pd.DataFrame(results).sort_values(
        "validation_average_precision", ascending=False
    )
    comparison.to_csv(COMPARISON_PATH, index=False)
    best_name = str(comparison.iloc[0]["experiment"])
    best_model = trained_models[best_name]

    # Select the operating threshold using validation data only. F2 weights
    # recall more than precision, which is often appropriate for triage.
    best_validation_probabilities = positive_probabilities(best_model, x_validation)
    threshold_table = compare_thresholds(y_validation, best_validation_probabilities)
    threshold_table.to_csv(THRESHOLD_PATH, index=False)
    best_threshold_row = max(
        threshold_table.to_dict(orient="records"),
        key=lambda row: (row["f2"], row["recall"], -abs(row["threshold"] - 0.5)),
    )
    selected_threshold = float(best_threshold_row["threshold"])

    joblib.dump(best_model, MODEL_PATH)
    metadata = {
        "model_file": MODEL_PATH.name,
        "selected_experiment": best_name,
        "decision_threshold": selected_threshold,
        "threshold_selection_metric": "validation F2",
        "random_state": RANDOM_STATE,
        "dataset_sha256": dataset_sha256,
        "positive_label": "critical",
        "text_column": TEXT_COLUMN,
        "label_column": PRIORITY_COLUMN,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name="selected-validation-threshold"):
        mlflow.log_param("selected_experiment", best_name)
        mlflow.log_param("dataset_sha256", dataset_sha256)
        mlflow.log_param("threshold_selection_metric", "validation_f2")
        mlflow.log_metric("selected_threshold", selected_threshold)
        mlflow.log_metric("validation_f2_at_selected_threshold", best_threshold_row["f2"])
        mlflow.log_metric(
            "validation_recall_at_selected_threshold", best_threshold_row["recall"]
        )

    print(f"\nSelected model by validation average precision: {best_name}")
    print(f"Selected threshold by validation F2: {selected_threshold:.2f}")
    print(f"MLflow tracking directory: {PROJECT_ROOT / 'mlruns'}")
    print(f"Model and comparison tables saved under: {ARTIFACTS_DIR}")
    print("The test partition was not used for model or threshold selection.")


if __name__ == "__main__":
    main()
