"""Evaluate the already-selected model once on the untouched test partition."""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.train import (
    ARTIFACTS_DIR,
    METADATA_PATH,
    MODEL_PATH,
    load_dataset,
    positive_probabilities,
    split_dataset,
)


def main() -> None:
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "Trained model files are missing. Run `python -m src.train` first."
        )

    descriptions, labels = load_dataset()
    _x_train, _x_validation, x_test, _y_train, _y_validation, y_test = split_dataset(
        descriptions, labels
    )
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    threshold = float(metadata["decision_threshold"])
    model = joblib.load(MODEL_PATH)
    probabilities = positive_probabilities(model, x_test)
    predictions = probabilities >= threshold

    metrics = {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "test_rows": int(len(y_test)),
    }
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=["Non-critical", "Critical"]
    )
    display.plot(cmap="Blues", values_format="d", colorbar=False)
    plt.title(f"Untouched test set (threshold={threshold:.2f})")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    precision, recall, _thresholds = precision_recall_curve(y_test, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label="Test precision-recall curve")
    selected_precision = precision_score(y_test, predictions, zero_division=0)
    selected_recall = recall_score(y_test, predictions, zero_division=0)
    plt.scatter(
        [selected_recall],
        [selected_precision],
        color="red",
        label=f"Selected threshold ({threshold:.2f})",
        zorder=3,
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall on the untouched test set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "precision_recall.png", dpi=160)
    plt.close()

    (ARTIFACTS_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print(f"Confusion matrix: {ARTIFACTS_DIR / 'confusion_matrix.png'}")
    print(f"Precision-recall plot: {ARTIFACTS_DIR / 'precision_recall.png'}")
    print("No model or threshold selection was performed on the test partition.")


if __name__ == "__main__":
    main()
