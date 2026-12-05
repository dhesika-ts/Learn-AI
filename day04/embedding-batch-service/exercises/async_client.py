# Optional exercise: call the local API asynchronously.
#
# TODO: Use an async HTTP client to POST a batch to the embedding endpoint.
# TODO: Print or inspect the structured response.
# TODO: Handle connection errors, HTTP errors, and client-side timeouts.
#
# Example endpoint once the API is running:
#     http://127.0.0.1:8000/embeddings
import asyncio
import httpx
from app.config import MAX_CONCURRENCY, TIMEOUT_SECONDS

from day01.httpx_batch import TIMEOUT_SECONDS
class AsyncEmbeddingClient:
    def __init__(self,base_url:str="http://127.0.0.1:8000"):
        self.base_url = base_url
        self.client = httpx.AsyncClient(base_url=self.base_url,timeout=TIMEOUT_SECONDS)

    async def get_embeddings(self, texts:list[str]):
        payload= {"texts": texts}
        semaphore= asyncio.Semaphore(MAX_CONCURRENCY)  # Limit concurrent requests to 5
        async with self.client as client:
            async with semaphore:
                response= await client.post("/embeddings",json=payload)
                response.raise_for_status()  # Raise an exception for HTTP errors
                return response.json()  # Return the structured response

    