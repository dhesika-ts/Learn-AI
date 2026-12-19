import copy
import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, TensorDataset

# --- 1. SETTINGS & HYPERPARAMETERS ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

SEED = 42
MAX_FEATURES = 5000     # Vocabulary size for TF-IDF
HIDDEN_SIZE = 64        # Neurons in the hidden layer
DROPOUT = 0.1           # Randomly turns off 10% of neurons during training to prevent overfitting
WEIGHT_DECAY = 1e-2     # Regularization penalty on large weights
BATCH_SIZE = 128        # Tickets processed per step
EPOCHS = 30             # Maximum training passes
PATIENCE = 5            # Stop early if validation loss doesn't improve for 5 epochs
CLIP_NORM = 1.0         # Cap gradient size at 1.0 to keep training stable
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 2. PYTORCH TWO-LAYER CLASSIFIER ---
class TicketClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),  # Layer 1: Input -> Hidden
            nn.ReLU(),                           # Activation function
            nn.Dropout(dropout),                 # Regularization: prevents memorization
            nn.Linear(hidden_size, 2)            # Layer 2: Hidden -> 2 raw scores (Non-Critical vs Critical)
        )

    def forward(self, x):
        return self.net(x)


# --- 3. DATA LOADING & 70/15/15 SPLIT ---
def prepare_data():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Load and clean CSV (same logic as Day 11)
    df = pd.read_csv(DATA_PATH)[["Ticket Description", "Ticket Priority"]].dropna()
    df["text"] = df["Ticket Description"].astype(str).str.strip()
    df["target"] = (df["Ticket Priority"].astype(str).str.strip().str.lower() == "critical").astype(int)
    df = df[df["text"] != ""].drop_duplicates("text")

    # Split: 70% Train, 15% Validation (for early stopping), 15% Test (final exam)
    X_train, X_temp, y_train, y_temp = train_test_split(
        df["text"], df["target"], test_size=0.30, random_state=SEED, stratify=df["target"]
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    # Convert text to numbers using TF-IDF (fit ONLY on train data to prevent data leakage)
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES)
    X_train_vec = vectorizer.fit_transform(X_train).toarray().astype(np.float32)
    X_val_vec = vectorizer.transform(X_val).toarray().astype(np.float32)
    X_test_vec = vectorizer.transform(X_test).toarray().astype(np.float32)

    # Wrap in TensorDataset & DataLoader (just like your StudentModel!)
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_vec), torch.tensor(y_train.values, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val_vec), torch.tensor(y_val.values, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_loader, val_loader, X_train, y_train.values, X_test_vec, y_test.values, X_test, vectorizer


# --- 4. PYTORCH TRAINING FUNCTION (WITH EARLY STOPPING & GRAD CLIPPING) ---
def train_pytorch(optimizer_name, train_loader, val_loader, input_size, y_train):
    model = TicketClassifier(input_size, HIDDEN_SIZE, DROPOUT).to(DEVICE)

    # Handle class imbalance by giving more weight to the minority "critical" class
    counts = np.bincount(y_train)
    weights = torch.tensor(len(y_train) / (2.0 * counts), dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)

    # Choose between SGD and AdamW (both include weight_decay regularization)
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_weights = None
    no_improve_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        # --- FORWARD & BACKWARD PASS ---
        model.train()  # Turns Dropout ON
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)

            optimizer.zero_grad()                       # 1. Clear old gradients
            logits = model(batch_X)                     # 2. Forward propagation (guess)
            loss = criterion(logits, batch_y)           # 3. Calculate CrossEntropyLoss
            loss.backward()                             # 4. Backward propagation (find .grad)
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)  # 5. Clip gradients to max norm 1.0
            optimizer.step()                            # 6. Update weights

        # --- VALIDATION CHECK (FOR EARLY STOPPING) ---
        model.eval()   # Turns Dropout OFF
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                val_loss += criterion(model(batch_X), batch_y).item() * len(batch_y)
        val_loss /= len(val_loader.dataset)

        mlflow.log_metric("val_loss", val_loss, step=epoch)

        # Save the best model checkpoint; stop if no improvement for 5 epochs
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= PATIENCE:
                print(f"[{optimizer_name.upper()}] Early stopping triggered at epoch {epoch}")
                break

    model.load_state_dict(best_weights)  # Restore best model weights
    return model


# --- 5. EVALUATION HELPER ---
def evaluate(y_true, y_pred, name):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f} | F1 Score: {f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=["Non-Critical", "Critical"]))
    return acc, f1


# --- 6. MAIN WORKFLOW & MLFLOW TRACKING ---
def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("day15-ticket-intelligence")

    train_loader, val_loader, X_train_raw, y_train, X_test_vec, y_test, X_test_raw, vectorizer = prepare_data()
    input_size = X_test_vec.shape[1]

    best_f1 = -1.0
    best_model = None

    # A. Train & Compare PyTorch Optimizers (SGD vs AdamW)
    for opt_name in ["sgd", "adamw"]:
        with mlflow.start_run(run_name=f"pytorch-{opt_name}"):
            mlflow.log_params({"optimizer": opt_name, "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY})

            model = train_pytorch(opt_name, train_loader, val_loader, input_size, y_train)

            # Predict on Test Set
            model.eval()
            with torch.no_grad():
                logits = model(torch.tensor(X_test_vec).to(DEVICE))
                preds = torch.argmax(logits, dim=1).cpu().numpy()

            acc, f1 = evaluate(y_test, preds, f"PyTorch ({opt_name.upper()})")
            mlflow.log_metrics({"test_accuracy": acc, "test_f1": f1})

            if f1 > best_f1:
                best_f1 = f1
                best_model = model

    # B. Train & Evaluate Scikit-Learn Baseline
    with mlflow.start_run(run_name="sklearn-baseline"):
        sklearn_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=MAX_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))
        ])
        sklearn_pipe.fit(X_train_raw, y_train)
        sk_preds = sklearn_pipe.predict(X_test_raw)

        acc, f1 = evaluate(y_test, sk_preds, "Scikit-Learn Baseline")
        mlflow.log_metrics({"test_accuracy": acc, "test_f1": f1})

    # C. Save Both Models & Vectorizer
    torch.save(best_model.state_dict(), ARTIFACTS_DIR / "best_pytorch_model.pt")
    joblib.dump(vectorizer, ARTIFACTS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(sklearn_pipe, ARTIFACTS_DIR / "sklearn_baseline.joblib")
    print(f"\nSaved all models to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
