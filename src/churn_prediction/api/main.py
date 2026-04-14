from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from churn_prediction.api.schemas import PredictionRequest, PredictionResponse
from churn_prediction.core.logging import configure_logging
from churn_prediction.services.inference import InferenceService

LOGGER = logging.getLogger(__name__)
service: InferenceService | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global service
    configure_logging()
    try:
        service = InferenceService()
    except FileNotFoundError:
        LOGGER.warning("artifacts_not_found")
        service = None
    yield


app = FastAPI(title="Churn Prediction API", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def add_latency_header(request: Request, call_next):
    started_at = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - started_at) * 1000
    response.headers["X-Response-Time-ms"] = f"{latency_ms:.2f}"
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not found. Run training first.",
        )
    probability, prediction = service.predict(payload.model_dump())
    LOGGER.info(
        "prediction_generated",
        extra={"extra_context": {"prediction": prediction, "probability": round(probability, 4)}},
    )
    return PredictionResponse(churn_probability=probability, churn_prediction=prediction)
