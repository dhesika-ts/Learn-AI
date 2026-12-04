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