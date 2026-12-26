# Learn_AI

## Day 01: Synchronous and asynchronous Python

The Day 01 examples compare sequential HTTP requests with concurrent asynchronous requests using `asyncio` and HTTPX. They also show a concurrency limit, request timeouts, error handling, and elapsed-time comparison. The examples touch on threads and the GIL as related concurrency concepts; the runnable HTTP examples use async I/O rather than threads.

- `day01/asyncio.ipynb`: run the notebook cells in VS Code with the project `.venv` selected as the Python kernel.
- `day01/httpx_batch.py`: runnable script version of the sequential-versus-async request comparison.

From the repository root, install HTTPX if needed and run the script:

```powershell
.\.venv\Scripts\python.exe -m pip install httpx
.\.venv\Scripts\python.exe day01\httpx_batch.py
```

The requests use public demo endpoints. The invalid-domain and delayed requests are intentional examples of failures/timeouts; elapsed times and results can vary with network conditions.

## Day 02 API

Install the lesson dependencies and start the API from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn day02.myfile:app --reload
```

- `GET /health` returns `{"status": "healthy"}`.
- `POST /product` accepts `{"text": "This product is great"}` and returns a rule-based prediction and demonstration confidence. The confidence is not a calibrated model probability.
- `GET /stream` is a Server-Sent Events stream that emits one message every 0.2 seconds.

Product text must be a non-empty string of at most 500 characters. Invalid or missing text returns FastAPI/Pydantic's `422` validation response.

## Day 03: Vector similarity search

`day03/vector_search.py` creates 100,000 seeded random vectors with 128 dimensions and a query vector. It demonstrates vectorized dot-product similarity, cosine similarity, and Euclidean (L2) distance, then uses `np.argpartition()` to retrieve five candidates for each metric without fully sorting all 100,000 scores.

Run it from the repository root with the project environment:

```powershell
.\.venv\Scripts\python.exe day03\vector_search.py
```

The script prints the shapes of the vectors, query, and score arrays. Raw dot product and raw L2 distance can rank vectors differently from cosine similarity because they are affected by vector magnitudes. After normalizing vectors to unit length, dot product is cosine similarity, and normalized L2 distance produces the same top-five candidates as cosine similarity. `np.argpartition()` does not sort those five candidates, so their printed order is not a ranking.

## Day 04: Batch embedding API

The Week 1 project scaffold is in `day04/embedding-batch-service/`. It is designed for a future embedding service, but currently uses a deterministic local stub rather than a real model.

- `app/main.py`: FastAPI application with `GET /health` and `POST /embeddings`.
- `app/schemas.py`: request and response models. The request currently accepts 1–20 text items.
- `app/embedding.py`: asynchronous deterministic embedding stub.
- `app/config.py`: concurrency and timeout settings.
- `tests/` and `exercises/`: test and async-client exercise scaffolds.
- `Dockerfile` and `.github/workflows/ci.yml`: implementation placeholders.

Start the API from the repository root:

```powershell
Set-Location .\day04\embedding-batch-service
..\..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the endpoints. `GET /health` returns `{"status": "ok"}`. A `POST /embeddings` request has this shape:

```json
{
  "texts": ["what is RAG?", "what is an embedding?"]
}
```

The endpoint returns one JSON array containing all results. The stub waits one second for each text, and the endpoint processes the batch sequentially. Day 04's Dockerfile and CI workflow are still placeholders. GitHub only discovers workflow files under the repository-root `.github/workflows/`, so the nested CI placeholder must be moved there to run automatically.

## Day 05: Dockerizing the embedding API

The Day 05 service in `day05/embedding-batch-service/` includes a Dockerfile and `requirements.txt`. The image installs the API dependencies, copies the `app/` package, and starts Uvicorn listening on port 8000. The async client runs on the host and reads the API's newline-delimited JSON response incrementally.

Install and start Docker Desktop first. From the repository root, build the image and run a container:

```powershell
docker build -t day05-embedding-api .\day05\embedding-batch-service
docker run --rm --name day05-api -p 8000:8000 day05-embedding-api
```

The build context is the Day 05 service folder, so Dockerfile `COPY` paths are relative to that folder. `-p 8000:8000` maps port 8000 on your computer to port 8000 in the container. While the container is running, open `http://localhost:8000/docs` to try the API or `http://localhost:8000/health` for the health check. Press `Ctrl+C` in the terminal running the container to stop it; `--rm` removes the stopped container.

With the container running, use a second PowerShell terminal to run the client from the repository root:

```powershell
Set-Location .\day05\embedding-batch-service
..\..\.venv\Scripts\python.exe -m exercises.async_client
```

The client prompts for comma-separated texts and prints each embedding as it arrives. Run the client tests from the same service directory with:

```powershell
..\..\.venv\Scripts\python.exe -m pytest tests\test_async_client.py -q
```

## Day 06: Classification and model evaluation

`day06/classification_exercise.py` uses scikit-learn's built-in breast cancer dataset to compare decision-tree depths, plot learning curves, and evaluate a final tree. It also calls `compare_regularization()` from `day06/regularization_exercise.py`. That function compares L1 and L2 logistic regression across several `C` values using a scaled pipeline and 5-fold cross-validation on the training split. It prints each setting's mean and standard deviation of accuracy; it does not evaluate the regularized models on the test set.

Install the exercise dependencies if needed, then run the module from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-learn matplotlib
.\.venv\Scripts\python.exe -m day06.classification_exercise
```

## Day 07: Classification metrics and threshold tuning

`day07/classifier_thresholds.py` is a TODO scaffold for a simulated imbalanced ticket-classification exercise. Implement the classifier, precision, recall, accuracy, F1, confusion matrix, ROC AUC, average precision, and ROC/precision-recall plots. Compare thresholds 0.3, 0.5, and 0.7, then select the one with the lowest validation cost: false negatives × $5,000 (missed critical tickets) plus false positives × $200 (incorrectly escalated normal tickets). Keep the test split untouched until the threshold is selected.

After completing the TODOs, run it from the repository root with scikit-learn and matplotlib installed:

```powershell
.\.venv\Scripts\python.exe -m day07.classifier_thresholds
```

## Day 08: Linear and logistic regression

`day08/regression_exercise.py` uses a reproducible two-feature dataset to compare linear and logistic regression, calculate sigmoid probabilities from logits, plot a decision boundary, calculate binary cross-entropy, take a logistic-regression gradient-descent step, and compare L1/L2 regularization across `C` values with cross-validation. The script runs each section in order and prints example results.

Install the dependencies if needed, then run the exercise from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy scikit-learn matplotlib
.\.venv\Scripts\python.exe -m day08.regression_exercise
```

## Day 09: Decision trees, bagging, and boosting

`day09/ensemble_exercise.py` is a step-by-step exercise scaffold using the built-in breast cancer dataset. It guides you through decision-tree complexity, random-forest bagging, gradient boosting and its `learning_rate`/`n_estimators`/tree-complexity settings, overfitting checks, and a comparison of Logistic Regression, Random Forest, Gradient Boosting, and LightGBM. Implement the TODOs in order; compare precision, recall, F1, training time, and prediction time on the same validation split, and reserve the test split for final evaluation.

Install the dependencies if needed, then run the exercise from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-learn lightgbm
.\.venv\Scripts\python.exe -m day09.ensemble_exercise
```

## Day 10: Data leakage and feature selection

`day10/feature_selection_leakage.py` is a TODO scaffold using scikit-learn's built-in breast cancer dataset. First, intentionally select features before splitting and record the resulting test accuracy to demonstrate how using test labels during feature selection contaminates evaluation. Then split the data first, put `SelectKBest` and Logistic Regression in a pipeline, fit on training data only, and compare the pipeline's test accuracy. The exercise comments also review preprocessing, target, temporal, duplicate-record, and feature-selection leakage, and why pipelines help prevent it. Leakage can make scores optimistic, but the leaked approach is not guaranteed to score higher on every split.

Install scikit-learn if needed, then implement the TODOs and run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-learn
.\.venv\Scripts\python.exe -m day10.feature_selection_leakage
```

## Day 11: Ticket intelligence with scikit-learn

The [`day11/ticket-intelligence/`](./day11/ticket-intelligence/README.md) project uses ticket descriptions and supplied priority labels to build TF-IDF classification baselines. It covers model comparison, MLflow tracking, validation-based threshold selection, held-out evaluation, JSON prediction, and a leakage demonstration. The README documents the dataset source, label limitations, and reproducibility details.

## Day 12: Neural network from scratch with NumPy

[`day12/neural_network_exercise.py`](./day12/neural_network_exercise.py) implements a small binary-classification network without a deep-learning framework. It demonstrates weight initialization, ReLU and sigmoid activations, binary cross-entropy, forward propagation, backpropagation with the chain rule, and gradient-descent updates on a synthetic dataset.

Run it from the repository root:

```powershell
.\.venv\Scripts\python.exe day12\neural_network_exercise.py
```

## Day 13: PyTorch fundamentals

The scripts in `day13/` introduce PyTorch tensors and autograd, custom `nn.Module` classes, and a small multilayer classifier. `pytorch_fundamentals.py` trains `StudentModel` with mini-batches, `BCEWithLogitsLoss`, and Adam, then checks accuracy on held-out synthetic examples. `Mynetwork.py` shows explicit linear layers and ReLU/sigmoid forward passes.

Run the training example from the repository root:

```powershell
.\.venv\Scripts\python.exe day13\pytorch_fundamentals.py
```

## Day 14: Regularization and early stopping

[`day14/regularization_norm.py`](./day14/regularization_norm.py) builds a PyTorch classifier with a residual block, layer normalization, dropout, and AdamW weight decay. Its training loop compares training and validation loss, keeps the best validation checkpoint, and stops when validation loss no longer improves. The held-out split is used for early stopping in this exercise, so it should not also be treated as an untouched final test set.

Run it from the repository root:

```powershell
.\.venv\Scripts\python.exe day14\regularization_norm.py
```

## Day 15: PyTorch ticket intelligence

The [`day15/ticket-intelligence/`](./day15/ticket-intelligence/README.md) project revisits the Day 11 ticket data with a two-layer PyTorch classifier. It compares SGD and AdamW, uses class-weighted cross-entropy, dropout, weight decay, gradient clipping, validation-loss early stopping, and reports accuracy, F1, and per-class classification metrics. A TF-IDF/logistic-regression scikit-learn baseline and MLflow tracking are included.

From the repository root, install the Day 15 dependencies and run the training script:

```powershell
.\.venv\Scripts\python.exe -m pip install -r day15\ticket-intelligence\requirements.txt
Set-Location .\day15\ticket-intelligence
..\..\.venv\Scripts\python.exe -m src.train_model
```

The script saves the PyTorch checkpoint, TF-IDF vectorizer, and sklearn baseline under `day15/ticket-intelligence/artifacts/`; it prints the comparison and reports metrics to MLflow. Note: the current script uses test F1 to select between its PyTorch optimizer runs. Its test metrics are therefore not an untouched final estimate; select the optimizer using validation data before interpreting test performance as a final generalization score.

## Day 16: Tokenization and embeddings

`day16/tokenizer.py` demonstrates subword tokenization with a Hugging Face `bert-base-uncased` tokenizer, including token strings, token IDs, character counts, and token counts. It also shows how to create and query a PyTorch embedding table.

Install the dependencies and run the example from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install torch transformers
.\.venv\Scripts\python.exe day16\tokenizer.py
```

## Day 17: Scaled dot-product attention

`day17/Attention.py` constructs a small query, key, and value example, scales dot-product scores, applies softmax, validates attention-weight row sums, and multiplies the weights by the value vectors. The example prints the score, weight, and output shapes.

Run it with PyTorch installed:

```powershell
.\.venv\Scripts\python.exe day17\Attention.py
```

## Day 18: Multi-head and causal attention

`day18/multi-head-casual-attention.py` uses `torch.nn.MultiheadAttention` with a causal mask and multiple attention heads. `day18/transformers.py` demonstrates independent query, key, and value projections, position embeddings, causal masking, and softmax attention weights.

Run both examples from the repository root:

```powershell
.\.venv\Scripts\python.exe day18\multi-head-casual-attention.py
.\.venv\Scripts\python.exe day18\transformers.py
```

## Day 19: Transformer text generation

`day19/greedy_top-p_top-k.py` compares greedy decoding, top-k sampling, and top-p sampling with a Hugging Face `distilgpt2` text-generation pipeline. `day19/mini_tranformer.py` implements a small Transformer block with causal multi-head attention, residual connections, layer normalization, and a feed-forward network. `day19/transformer_arch.py` loads masked-Language, causal-Language, and sequence-to-sequence model architectures and reports their configuration and parameter counts.

Install the model dependencies and run the examples:

```powershell
.\.venv\Scripts\python.exe -m pip install torch transformers
.\.venv\Scripts\python.exe day19\greedy_top-p_top-k.py
.\.venv\Scripts\python.exe day19\mini_tranformer.py
.\.venv\Scripts\python.exe day19\transformer_arch.py
```

The generation and architecture scripts download pretrained models from Hugging Face on the first run, so network access and Hugging Face model licensing/terms may apply.

## Day 20: Hugging Face ticket classifier

`day20/huggingface_model_classifier` fine-tunes `distilbert-base-uncased` for binary support-ticket classification using `support_ticket_text_labels_balanced.csv`. It:

- splits the data into reproducible train, validation, and test sets;
- tokenizes text and trains with Hugging Face `Trainer`;
- reports held-out accuracy, precision, recall, F1, confusion matrix, and classification report;
- compares the Transformer with a TF-IDF plus Logistic Regression baseline;
- benchmarks p50/p95 prediction latency for both approaches; and
- saves and loads the final text classifier for inference.

Install the required packages and run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install pandas numpy scikit-learn torch transformers datasets
.\.venv\Scripts\python.exe day20\huggingface_model_classifier
```

The script downloads `distilbert-base-uncased` the first time it runs. It saves training output under `day20/distilbert_issue_classifier/` and the final model under `day20/final_distilbert_model/`. Training can take substantial time and will use a CUDA GPU automatically when PyTorch detects one.

## Day 21: Semantic search

[`day21/semantic_search.py`](./day21/semantic_search.py) encodes example support incidents and a query with `sentence-transformers/all-MiniLM-L6-v2`, then ranks the incidents by cosine similarity. It prints the five closest matches with their similarity scores.

Install the package and run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install sentence-transformers
.\.venv\Scripts\python.exe day21\semantic_search.py
```

The first run downloads the model from Hugging Face. Similarity is semantic relevance, not a classification confidence or a calibrated probability.

## Day 22: Ticket Intelligence API, Docker, and MLflow

[`day22/ticket-intelligence/`](./day22/ticket-intelligence/README.md) packages the Day 15 ticket-priority task as a trainable scikit-learn classifier and FastAPI service. It groups the supplied `Critical` priority as the positive label and `High`, `Medium`, and `Low` as `Non-Critical`. `POST /predict` returns the label, predicted-class confidence, model name, and inference latency.

From the repository root, install the Day 22 requirements, train the model, and start the API:

```powershell
Set-Location .\day22\ticket-intelligence
..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\..\.venv\Scripts\python.exe -m src.train
..\..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the endpoint. MLflow tracks model name, hyperparameters, held-out accuracy/F1, fit duration, and p50/p95 inference latency. The project README covers the MLflow UI and API request examples.

To start the API and MLflow server in Docker, install Docker Desktop and run `docker compose up --build` from `day22/ticket-intelligence/`. The API is available on port 8000 and MLflow on port 5000. Training and evaluation use a stratified held-out test split; the single model's test metrics are reported but are not used to select hyperparameters.
