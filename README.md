# Learn_AI

day01- thread, sync, GIL, asyncio

day02- fastapi, pydantic

## Day 02 API

Install the lesson dependencies and start the API from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r day02\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn day02.main:app --reload
```

- `GET /health` returns `{"status": "healthy"}`.
- `POST /product` accepts `{"text": "This product is great"}` and returns a rule-based prediction and demonstration confidence. The confidence is not a calibrated model probability.
- `GET /stream` is a Server-Sent Events stream that emits one message every 0.2 seconds.

Product text must be a non-empty string of at most 500 characters. Invalid or missing text returns FastAPI/Pydantic's `422` validation response.