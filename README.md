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
