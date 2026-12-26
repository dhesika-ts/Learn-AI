import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(PROJECT_ROOT / "artifacts" / "ticket_classifier.joblib"))
).expanduser()
MODEL_NAME = os.getenv("MODEL_NAME", "day22-ticket-tfidf-logistic-regression")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "day22-ticket-intelligence")
MAX_TEXT_LENGTH = 500
