# Optional exercise: call the local API and consume its JSON Lines stream.
import asyncio
import json
from collections.abc import AsyncIterator

import httpx

from app.config import TIMEOUT_SECONDS


class AsyncEmbeddingClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url
        self.transport = transport

    async def get_embeddings(
        self, texts: list[str]
    ) -> AsyncIterator[dict[str, object]]:
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=TIMEOUT_SECONDS,
                transport=self.transport,
            ) as client:
                async with client.stream(
                    "POST", "/embeddings", json={"texts": texts}
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line:
                            yield json.loads(line)
        except httpx.HTTPStatusError as error:
            print(f"API returned HTTP {error.response.status_code}.")
            raise
        except httpx.RequestError as error:
            print(f"Could not reach the embedding API: {error}")
            raise
        except json.JSONDecodeError as error:
            print(f"The API returned invalid JSON: {error}")
            raise

    async def main(self):
        texts = [
            text.strip()
            for text in input("Enter texts separated by commas: ").split(",")
            if text.strip()
        ]
        if not texts:
            print("Enter at least one text.")
            return

        async for embedding in self.get_embeddings(texts):
            print("Embedding:", embedding)


if __name__ == "__main__":
    asyncio.run(AsyncEmbeddingClient().main())
