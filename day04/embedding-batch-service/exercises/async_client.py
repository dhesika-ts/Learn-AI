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
import json
from app.config import MAX_CONCURRENCY, TIMEOUT_SECONDS

class AsyncEmbeddingClient:
    def __init__(self,base_url:str="http://127.0.0.1:8000"):
        self.base_url = base_url
        self.client = httpx.AsyncClient(base_url=self.base_url,timeout=TIMEOUT_SECONDS)

    async def get_embeddings(self, texts:list[str]):
        payload= {"texts": texts}
        semaphore= asyncio.Semaphore(MAX_CONCURRENCY)  # Limit concurrent requests to 5
        async with self.client as client:
            async with semaphore:
                try:
                    async with client.stream("POST", "/embeddings", json={"texts": texts}) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if line:
                                print(json.loads(line))
                except httpx.HTTPError as e:
                    print(f"Error fetching embeddings: {e}")
                    raise
                except httpx.RequestError as e:
                    print(f"Request error: {e}")
                    raise
                except Exception as e:
                    print(f"Unexpected error: {e}")
                    raise

    async def main(self):
        texts= input("Enter texts separated by commas:").split(",")
        embeddings= await self.get_embeddings(texts)
        print("Embeddings response:", embeddings)


if __name__ == "__main__":
    asyncio.run(AsyncEmbeddingClient().main())