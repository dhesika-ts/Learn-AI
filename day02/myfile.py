from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Literal
import re
import asyncio
import json


app=FastAPI(title="Day 02: FastAPI and Pydantic")

# Work through this checklist one item at a time; write the implementation yourself.

# 1. Health endpoint
#    Add GET /health. Return a JSON object whose status is exactly "healthy".
#    Try it in /docs before moving on.
@app.get("/health")
def health():
    return {"status": "healthy"}

# 2. Request model with Pydantic
#    Define a model for the product request with one required field: text.
#    It must be a string, contain 1-500 characters, and reject whitespace-only text.
#    Consider whether surrounding whitespace should be stripped.
class ProductRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500, strip_whitespace=True)


# 3. Response model
#    Define the response shape: prediction (positive, negative, or neutral)
#    and confidence (a number from 0 to 1).
#    Document confidence as a demonstration value, not a calibrated probability.
class ProductResponse(BaseModel):
    prediction: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0, le=1)

# 4. Basic prediction rules
#    Pick a few positive and negative keywords.
#    Compare whole words without caring about capitalization.
#    More positive matches => positive; more negative matches => negative;
#    a tie or no matches => neutral.
#    Choose simple demonstration confidence values for each outcome.
positive_words = {"good", "great", "love", "excellent", "happy"}
negative_words = {"bad", "hate", "poor", "terrible", "sad"}

# 5. Product endpoint
#    Add POST /product. Validate its JSON body with your request model,
#    apply your rules, then return the response model.
#    Check that invalid input produces HTTP 422 rather than a successful prediction.

@app.post("/product", response_model=ProductResponse)
def predict_product(request: ProductRequest) -> ProductResponse:
    words=set(re.findall(r"\b\w+\b", request.text.casefold()))
    positive_hits=len(words & positive_words)
    negative_hits=len(words & negative_words)
    if positive_hits>negative_hits:
        prediction="positive"
        confidence=0.85
    elif negative_hits>positive_hits:
        prediction="negative"
        confidence=0.85 
    else:
        prediction="neutral"
        confidence=0.60
    return ProductResponse(prediction=prediction, confidence=confidence)

# 6. Server-Sent Events endpoint
#    Add GET /stream using a streaming response with media type text/event-stream.
#    Create an async generator that keeps sending numbered JSON messages.
#    Format each event as a data line followed by a blank line.
#    Pause 0.2 seconds between messages (5 messages per second).
@app.get("/stream", response_class=StreamingResponse)
async def stream_events():
    async def event_generator():
        sequence=1
        while True:
            yield f"data: {json.dumps({'sequence': sequence, 'message': f'update {sequence}'})}\n\n"
            sequence+=1
            await asyncio.sleep(0.2)
    return StreamingResponse(event_generator(), media_type="text/event-stream")


# 7. Check the edge cases
#    Missing text, null, empty text, whitespace-only text, a non-string value,
#    and 501 characters should be rejected.
#    Valid text and exactly 500 characters should succeed.
#    Confirm /stream sends events continuously at roughly five per second.



# 8. Run and check the app (PowerShell)
#    Open a terminal with the repository root as its current folder.
#    Start the server; keep this terminal running:
#    .\.venv\Scripts\python.exe -m uvicorn day02.myfile:app --reload
#
#    In a second terminal, check the health endpoint:
#    Invoke-RestMethod http://127.0.0.1:8000/health
#    Expected result: status is healthy.
#
#    Or open http://127.0.0.1:8000/docs in your browser and try GET /health.
#    Stop the server with Ctrl+C in the terminal running Uvicorn.