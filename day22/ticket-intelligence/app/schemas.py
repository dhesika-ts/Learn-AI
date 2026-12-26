from pydantic import BaseModel, Field, field_validator

from .config import MAX_TEXT_LENGTH


class PredictRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        description="Support ticket text to classify.",
    )

    @field_validator("text")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Text must not be blank.")
        return value


class PredictResponse(BaseModel):
    label: str = Field(description="Predicted ticket priority: Critical or Non-Critical.")
    confidence: float = Field(ge=0.0, le=1.0)
    model_name: str
    inference_latency_ms: float = Field(ge=0.0)
