# Day 15: PyTorch Ticket Intelligence

This project uses the same ticket data and label source as
[`day11/ticket-intelligence`](../../day11/ticket-intelligence/README.md).
Only `Ticket Description` is used as model input. The positive class is the
provided `Ticket Priority == "critical"` label; ticket wording is never used
to invent labels.

## Run

From this directory, create an environment and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.train_model
```

The training program uses reproducible, stratified 70/15/15 train,
validation, and test splits. TF-IDF vocabulary is learned from training
descriptions only.

## What the code demonstrates

- A two-layer PyTorch classifier: TF-IDF input -> linear/ReLU/dropout ->
  two output logits.
- Class-weighted `CrossEntropyLoss` (to account for fewer critical tickets),
  forward and backward propagation, and `zero_grad`.
- Both SGD (with momentum) and AdamW, each with weight decay.
- Maximum gradient norm clipping of `1.0`.
- Validation-loss early stopping with restoration of the best checkpoint.
- `model.train()`, `model.eval()`, and `torch.no_grad()` for the right phases.
- Accuracy, precision, recall, F1, and per-class classification reports.
- SGD vs. AdamW comparison and a scikit-learn TF-IDF/logistic-regression baseline.
- MLflow run metrics and parameters, plus saved model artifacts.

The current script compares and selects the PyTorch optimizer using test F1.
Therefore, its test set is involved in model selection, and the reported test
metrics are not an untouched final estimate of generalization. For a strict
evaluation, choose the optimizer using validation metrics and consult the test
set only once afterward. The sklearn baseline is trained on the training
partition.

## Outputs

- `artifacts/best_pytorch_model.pt`: PyTorch model state dict.
- `artifacts/tfidf_vectorizer.joblib`: vectorizer required to prepare model input.
- `artifacts/sklearn_baseline.joblib`: fitted baseline pipeline.
- `mlflow.db` and `mlruns/`: local experiment tracking.

Accuracy, F1, and per-class reports are printed during the run. MLflow records
validation loss and test accuracy/F1 metrics.

Start the local tracking UI from this directory:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

This is a learning baseline, not a production triage system. Review false
negatives and require human review for consequential ticket decisions.
