"""FastAPI service around the ONNX bundle.

    INTENTLITE_BUNDLE=artifacts/minilm/onnx uvicorn intentlite.serve:app --port 8000

    curl -s localhost:8000/predict -H 'content-type: application/json' \
         -d '{"texts": ["I still have not received my new card"]}'

Predictions below the calibrated confidence threshold are marked ``route: "human"``
so the caller can hand the conversation to an agent instead of guessing.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from intentlite.inference import IntentClassifier

logger = logging.getLogger("intentlite.serve")


class PredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)
    top_k: int = Field(3, ge=1, le=10)


class Candidate(BaseModel):
    intent: str
    confidence: float


class IntentPrediction(BaseModel):
    intent: str
    confidence: float
    route: str = Field(description='"bot" if confidence >= threshold, otherwise "human"')
    top_k: list[Candidate]


class PredictResponse(BaseModel):
    model: str
    threshold: float
    predictions: list[IntentPrediction]


def create_app(bundle: str | None = None, quantized: bool | None = None) -> FastAPI:
    bundle = bundle or os.environ.get("INTENTLITE_BUNDLE", "artifacts/minilm/onnx")
    if quantized is None:
        quantized = os.environ.get("INTENTLITE_QUANTIZED", "1") != "0"
    threads = int(os.environ.get("INTENTLITE_THREADS", "0")) or None
    state: dict[str, IntentClassifier] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        clf = IntentClassifier(bundle, quantized=quantized, num_threads=threads)
        clf.predict(["warmup"])  # first ORT run allocates buffers; keep it off the hot path
        state["clf"] = clf
        logger.info("loaded %s from %s (%s)", clf.name, bundle, precision)
        yield
        state.clear()

    app = FastAPI(title="intentlite", version="0.1.0", lifespan=lifespan)
    precision = "int8" if quantized else "fp32"

    @app.middleware("http")
    async def timing_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": f"{state['clf'].name}-{precision}"}

    @app.get("/intents")
    def intents() -> list[str]:
        return state["clf"].labels

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        clf = state["clf"]
        preds = clf.predict(req.texts, top_k=req.top_k)
        return PredictResponse(
            model=f"{clf.name}-{precision}",
            threshold=clf.threshold,
            predictions=[
                IntentPrediction(
                    intent=p.intent,
                    confidence=round(p.confidence, 4),
                    route="bot" if p.is_confident else "human",
                    top_k=[Candidate(intent=i, confidence=round(c, 4)) for i, c in p.top_k],
                )
                for p in preds
            ],
        )

    return app


app = create_app()
