from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, HTTPException, Request

from .config import MODEL_NAME, MODEL_PATH
from .predictor import Prediction, TicketPredictor
from .schemas import PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.predictor = (
        TicketPredictor.load(MODEL_PATH, MODEL_NAME) if MODEL_PATH.is_file() else None
    )
    yield


app = FastAPI(
    title="Day 22 Ticket Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)


def get_predictor(request: Request) -> TicketPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="The classifier is not trained yet. Run `python -m src.train` first.",
        )
    return predictor


@app.get("/health")
def health(request: Request) -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "predictor", None) is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(
    request: PredictRequest,
    predictor: TicketPredictor = Depends(get_predictor),
) -> Prediction:
    return predictor.predict(request.text)
