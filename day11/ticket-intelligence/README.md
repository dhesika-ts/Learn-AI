# Ticket Intelligence: reproducible critical-ticket baseline

Build a reproducible text-classification baseline that estimates whether a support ticket is critical. The model returns both a binary prediction and the estimated probability.

## Dataset and label

Use the public [Customer Support Ticket Dataset on Kaggle](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset). The Kaggle page lists `Ticket Description` and `Ticket Priority`, including a `critical` priority. Its license is CC0: Public Domain.

The checked-in [`data/tickets.csv`](./data/tickets.csv) is a filtered snapshot of Kaggle dataset version 1, retrieved on 2026-12-14. It contains 8,469 rows and only the two columns below; customer identifiers, demographics, resolution fields, and other metadata were discarded.

SHA-256: `721744f703051153ed907b45533c287717d79f2c4bdf0ebab287b69849e6b365`

| Source column | Use |
| --- | --- |
| `Ticket Description` | The only model input |
| `Ticket Priority` | The provided label; `critical` is positive, every other non-empty priority is non-critical |

The code does **not** create labels by searching for words such as "urgent", "production", or "critical". It also ignores IDs, customer information, resolution/status fields, and other metadata. The Kaggle page does not establish how its priority labels were assigned, so inspect the data and treat results as a learning baseline—not as evidence of production performance. Confirm the source's label semantics and check for templated or duplicated examples before interpreting scores.

If you download a newer dataset copy, filter it to these same two columns before replacing the snapshot. Record the new dataset version and checksum so future runs can be reproduced.

## Project map

```text
ticket-intelligence/
|-- data/
|   |-- tickets.csv
|-- src/
|   |-- train.py
|   |-- evaluate.py
|   |-- predict.py
|   |-- leakage_demo.py
|-- notebooks/
|   |-- exploration.ipynb
|-- artifacts/
|   |-- confusion_matrix.png      (created by evaluation)
|   |-- precision_recall.png      (created by evaluation)
|   |-- model_comparison.csv      (created by training)
|   |-- threshold_comparison.csv  (created by training)
|-- requirements.txt
|-- README.md
```

## Build it one step at a time

Open a terminal in this folder. Use Python 3.11 or newer, create an environment, install the pinned dependencies, and select that environment as the VS Code interpreter:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

1. **Explore the labels and text.** Open `notebooks/exploration.ipynb`. Check the class counts, missing data, duplicate descriptions, and examples for each priority. Never derive target labels from ticket wording.
2. **Train and compare.** Run:

   ```powershell
   .\.venv\Scripts\python.exe -m src.train
   ```

   A fixed random seed creates stratified 70/15/15 train, validation, and test partitions. Exact duplicate descriptions are kept in only one row; conflicting duplicate labels are removed. A TF-IDF + Logistic Regression pipeline is fitted on training data. The experiments compare five `C` values, unigram/bigram features, a 5,000-feature limit, balanced class weights, and a LightGBM alternative.
3. **Inspect experiments.** Open MLflow's local UI:

   ```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

   Then visit `http://127.0.0.1:5000`. MLflow records one run per model experiment and a run for the selected validation threshold. `artifacts/model_comparison.csv` compares validation metrics; model selection uses validation average precision.
4. **Tune the decision threshold.** `artifacts/threshold_comparison.csv` compares thresholds from 0.05 through 0.95 using validation precision, recall, F1, and F2. The selected threshold maximizes validation F2 (recall-weighted). Neither model selection nor threshold selection uses test labels.
5. **Evaluate once on the untouched test set.** After training and choosing the threshold, run:

   ```powershell
   .\.venv\Scripts\python.exe -m src.evaluate
   ```

   This writes test metrics, a confusion matrix, and a precision-recall plot. Do not change the model or threshold based on this test result; doing so turns the test set into validation data.
6. **Try the JSON prediction interface.** From this folder, provide a JSON object with one `text` field:

   ```powershell
   '{"text":"Several users cannot access the payment service"}' | .\.venv\Scripts\python.exe -m src.predict
   ```

   Example output:

   ```json
   {"is_critical": true, "probability": 0.83, "threshold": 0.35}
   ```

   The probability is the model's estimated probability for the critical class; it is not guaranteed to be calibrated. `is_critical` applies the threshold chosen on validation data. You can also use `python -m src.predict --text "Ticket description here"`.
7. **See how leakage lies.** Run `.venv\Scripts\python.exe -m src.leakage_demo`. The intentionally leaked model receives a feature containing the answer (`critical` vs. `noncritical`); it exists only to demonstrate why test scores are meaningless when target information enters the features.

## Reproducibility and boundaries

- The split seed and model settings are explicit; TF-IDF is inside each scikit-learn pipeline, so its vocabulary is learned from training text only.
- Validation data is used for model comparison and threshold selection. The test set is held out until `src.evaluate`.
- MLflow's local SQLite database, trained model, generated tables, and plots are kept under this project and ignored by Git.
- The direct dependency versions are pinned. Reproducing a run also requires keeping the same dataset version and file checksum; transitive packages are resolved by pip, so capture `python -m pip freeze` for a long-lived experiment.
- This is a text-only research baseline, not an automated incident-response system. Review false negatives carefully and require human triage for consequential decisions.
