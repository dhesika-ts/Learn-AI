import asyncio

import httpx
import pytest

from app.main import app
from exercises.async_client import AsyncEmbeddingClient


def test_client_reads_json_lines_from_embedding_endpoint():
    client = AsyncEmbeddingClient(
        base_url="http://testserver",
        transport=httpx.ASGITransport(app=app),
    )

    async def collect_embeddings():
        return [
            embedding
            async for embedding in client.get_embeddings(["alpha", "beta"])
        ]

    embeddings = asyncio.run(collect_embeddings())

    assert [embedding["text"] for embedding in embeddings] == ["alpha", "beta"]
    assert all(isinstance(embedding["values"], list) for embedding in embeddings)


def test_client_raises_for_http_errors():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(503, json={"detail": "unavailable"})
    )
    client = AsyncEmbeddingClient(
        base_url="http://testserver",
        transport=transport,
    )

    async def collect_embeddings():
        return [embedding async for embedding in client.get_embeddings(["alpha"])]

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(collect_embeddings())
