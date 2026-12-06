# Day 04: Batch embedding API
import asyncio
from fastapi import FastAPI
import fastapi
import httpx
from .embedding import EmbeddingService
from .schemas import EmbeddingRequest, EmbeddingResponse
from fastapi.responses import StreamingResponse


# TODO 1: Create the FastAPI application.
app= FastAPI(title="Batch Embedding API", version="0.1.0")

# TODO 2: Add endpoint that accepts the request schema from schemas.py.
@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/embeddings")
async def get_embeddings(request: EmbeddingRequest):
    async def generate():
        service = EmbeddingService(2)
        for text in request.texts:
            values = await service.embed_text(text)
            item = EmbeddingResponse(text=text, values=values)
            yield item.model_dump_json() + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")

# TODO 3: Process every text through embedding.py and return the response schema.
# TODO 4: Limit concurrent work with a semaphore configured in config.py.
# TODO 5: Apply a timeout to each embedding operation and translate expected
#         failures into clear HTTP error responses.
# TODO 6: Keep request handling asynchronous; don't block the event loop.
#
# Example request:
# {
#     "texts": ["first sentence", "another sentence"]
# }
#
# Example response shape (use your chosen embedding dimension):
# {
#     "embeddings": [
#         {"text": "first sentence", "values": [/* floats */]},
#         {"text": "another sentence", "values": [/* floats */]}
#     ]
# }
#
# Design questions:
# - Should one failed text fail the whole batch, or return per-item errors?
# - What should happen when the batch is empty or too large?
# - Which exceptions should become 4xx responses, and which should be 5xx?
