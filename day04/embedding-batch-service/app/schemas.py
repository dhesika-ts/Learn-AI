# Define the Pydantic request and response models here.
from pydantic import BaseModel, Field
from typing import Literal
from fastapi import FastAPI

# TODO: Request model
# - A collection of text strings.
# - Validate the collection and each string.
# - accept 1-20 texts, reject empty or too-large batches, set a max length for each text, and reject empty strings, validate response structure
#
# Example input:
# {"texts": [
#     "what is rag?",
#     "what is retrieval augmented generation?",
#     "what is the difference between rag and chatgpt?"]}
class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(min_items=1, max_items=20, description="A list of text strings to embed. Each string must be non-empty and at most 500 characters long." )


#
# TODO: Response models
# - Include the original text so results can be matched to inputs.
# - Include an embedding as a list of numbers.
# - Decide how per-item failures should be represented, if supported.
#
# Example output shape:
# {
#     "embeddings": [
#         {"text": "what is rag?", "values": [0.1, 0.2]},
#         {"text": "what is retrieval augmented generation?", "values": [0.3, 0.4]},
#         {"text": "what is the difference between rag and chatgpt?", "values": [0.5, 0.6]}
#     ]
# }
class EmbeddingResponse(BaseModel):
    text: str = Field(description="The original text string that was embedded.")
    values: list[float] = Field(description="The embedding vector as a list of floating-point numbers.")
