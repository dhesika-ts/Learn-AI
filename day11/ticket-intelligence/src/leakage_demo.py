"""Compare a correct model with an intentionally target-leaked model.

Run after placing the dataset in data/tickets.csv:
    python -m src.leakage_demo

The leaked model is a teaching-only anti-pattern. Never deploy or report it.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from src.train import (
    Experiment,
    build_pipeline,
    load_dataset,
    positive_probabilities,
    split_dataset,
)


def main() -> None:
    descriptions, labels = load_dataset()
    (
        x_train,
        _x_validation,
        x_test,
        y_train,
        _y_validation,
        y_test,
    ) = split_dataset(descriptions, labels)

    proper_model = build_pipeline(Experiment(name="proper_logistic_regression"))
    proper_model.fit(x_train, y_train)
    proper_probabilities = positive_probabilities(proper_model, x_test)
    proper_predictions = proper_probabilities >= 0.5

    # Deliberately append a text token that directly reveals the target label.
    # This represents a feature that would not be available at prediction time.
    leaked_descriptions = descriptions.copy()
    leaked_descriptions.loc[:] = (
        descriptions.astype(str)
        + np.where(labels.eq(1), " priority critical", " priority noncritical")
    )
    leaked_train = leaked_descriptions.loc[x_train.index]
    leaked_test = leaked_descriptions.loc[x_test.index]
    leaked_model = build_pipeline(Experiment(name="intentional_target_leakage"))
    leaked_model.fit(leaked_train, y_train)
    leaked_probabilities = positive_probabilities(leaked_model, leaked_test)
    leaked_predictions = leaked_probabilities >= 0.5

    print("Teaching demonstration only — leaked scores are invalid estimates.")
    print(
        "Proper model: "
        f"test F1={f1_score(y_test, proper_predictions, zero_division=0):.4f}, "
        f"test AP={average_precision_score(y_test, proper_probabilities):.4f}"
    )
    print(
        "Leaked model: "
        f"test F1={f1_score(y_test, leaked_predictions, zero_division=0):.4f}, "
        f"test AP={average_precision_score(y_test, leaked_probabilities):.4f}"
    )
    print(
        "The leaked model sees a token derived from the answer. Its score must "
        "not be compared with the real baseline or used for deployment."
    )


if __name__ == "__main__":
    main()
