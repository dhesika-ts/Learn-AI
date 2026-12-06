# Week 1 uses a deterministic stub; do not call a real embedding service yet.
import asyncio

class EmbeddingService:
    def __init__(self, dimension: int = 2):
        self.dimension = dimension

    async def embed_text(self, text: str) -> list[float]:
        await asyncio.sleep(1)
        # Return a deterministic embedding based on the text.
        return [float(ord(c) % 256)/256 for c in text]

# TODO: Choose a fixed embedding dimension.
# TODO: Define a function that accepts one string and returns a list of floats.
# TODO: Ensure the same input always produces the same output.
# TODO: Decide how empty or invalid text is handled (the API schema may reject it).
#
# Example contract:
#     embed_text("hello") -> [float, float, ...]
#     embed_text("hello") == embed_text("hello")
#
# Keep this interface small so a real Azure OpenAI or other provider can replace
# the stub later without changing the API response shape.
