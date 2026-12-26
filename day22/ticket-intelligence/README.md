# Day 22: Ticket Intelligence API

Day 22 packages Day 15's support-ticket classification task as a small
trainable and deployable service. It uses the supplied ticket description and
priority columns. `Critical` is the positive class; `High`, `Medium`, and
`Low` are grouped as `Non-Critical`, matching Day 15's binary task.

The deployable model is a scikit-learn pipeline containing TF-IDF and
class-balanced Logistic Regression. It fits TF-IDF on training data only,
uses a reproducible stratified 80/20 split, and evaluates the held-out test
set once. The reported confidence is the predicted class probability, not a
calibrated estimate of operational risk.

## Run locally

From the repository root, install dependencies and train the model:

```powershell
Set-Location .\day22\ticket-intelligence
..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\..\.venv\Scripts\python.exe -m src.train
```

Training writes the serving model to `artifacts/ticket_classifier.joblib` and
records a run in the local `mlflow.db` tracking store. Start the API from the
same directory:

```powershell
..\..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

### Predict a ticket

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/predict `
  -ContentType "application/json" `
  -Body '{"text":"Payments are failing and the checkout is unavailable."}'
```

The response includes the predicted label, its confidence, model name, and
request inference latency:

```json
{
  "label": "Critical",
  "confidence": 0.81,
  "model_name": "day22-ticket-tfidf-logistic-regression",
  "inference_latency_ms": 0.43
}
```

`GET /health` reports whether a trained model is loaded. Prediction text must
contain non-whitespace characters and be no longer than 500 characters.

## MLflow tracking

Each training run is recorded in the `day22-ticket-intelligence` experiment.
The run logs the model name and TF-IDF/Logistic Regression hyperparameters,
plus held-out accuracy, precision, recall, F1, fit duration, and p50/p95
single-ticket inference latency. The fitted MLflow model and the joblib
serving artifact are both logged.

View local runs in a second terminal from this directory:

```powershell
..\..\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Then open `http://127.0.0.1:5000`. Set `MLFLOW_TRACKING_URI` to use a different
tracking server. Set `MODEL_PATH` to load or save the serving artifact at a
different location.

## Run with Docker

Install Docker Desktop, then from this directory run:

```powershell
docker compose up --build
```

Compose starts an MLflow tracking server on port 5000 and the API on port 8000.
The API container trains the model on first start, logs the run to MLflow, and
then serves predictions. Docker volumes preserve the model and MLflow database
across container restarts. Use `docker compose down` to stop the services;
`docker compose down -v` also removes their persisted model and tracking data.

## Run tests

From this directory:

```powershell
..\..\.venv\Scripts\python.exe -m pytest -q
```

This is a learning example, not an automated high-impact decision system.
Review model errors and keep human review for consequential ticket triage.
