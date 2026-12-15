"""Predict criticality from JSON on stdin or from a --text argument.

Example:
    echo {"text":"All users are unable to log in"} | python -m src.predict
"""

from __future__ import annotations

import argparse
import json
import sys

import joblib
import pandas as pd

from src.train import METADATA_PATH, MODEL_PATH, positive_probabilities


def read_text_argument() -> str:
    parser = argparse.ArgumentParser(description="Predict support-ticket criticality.")
    parser.add_argument("--text", help="Ticket description; otherwise read JSON stdin.")
    arguments = parser.parse_args()
    if arguments.text is not None:
        text = arguments.text
    else:
        request = json.load(sys.stdin)
        if not isinstance(request, dict) or not isinstance(request.get("text"), str):
            raise ValueError('Input JSON must be an object with a string "text" field.')
        text = request["text"]
    if not text.strip():
        raise ValueError("Ticket text must not be empty.")
    return text


def main() -> None:
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "Trained model files are missing. Run `python -m src.train` first."
        )

    text = read_text_argument()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)
    probability = float(positive_probabilities(model, pd.Series([text]))[0])
    threshold = float(metadata["decision_threshold"])
    result = {
        "is_critical": probability >= threshold,
        "probability": round(probability, 6),
        "threshold": threshold,
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
