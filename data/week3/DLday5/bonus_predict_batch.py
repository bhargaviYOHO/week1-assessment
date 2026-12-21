from contextlib import asynccontextmanager
from typing import List, Literal

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, field_validator


class TicketInput(BaseModel):
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty")
        return value


class PredictBatchRequest(BaseModel):
    tickets: List[TicketInput] = Field(..., min_length=1, max_length=100)


class TicketPrediction(BaseModel):
    category: str
    priority: Literal["Low", "Medium", "High", "Urgent"]
    confidence: float = Field(..., ge=0.0, le=1.0)


class PredictBatchResponse(BaseModel):
    predictions: List[TicketPrediction]
    count: int


def _load_classifier_at_startup() -> dict:
    return {"mode": "fallback"}


def _predict_one(text: str, state: dict) -> TicketPrediction:
    lowered = text.lower()
    if "charged" in lowered or "refund" in lowered or "invoice" in lowered:
        return TicketPrediction(category="Billing", priority="High", confidence=0.93)
    if "crash" in lowered or "down" in lowered or "error" in lowered:
        return TicketPrediction(category="Technical", priority="Urgent", confidence=0.91)
    return TicketPrediction(category="General", priority="Medium", confidence=0.75)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier = _load_classifier_at_startup()
    yield
    app.state.classifier = None


app = FastAPI(title="Ticket Batch Classifier", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    mode = getattr(app.state, "classifier", {}).get("mode", "unloaded")
    return {"status": "ok", "mode": mode}


@app.post("/predict-batch", response_model=PredictBatchResponse)
def predict_batch(payload: PredictBatchRequest) -> PredictBatchResponse:
    state = app.state.classifier
    predictions = [_predict_one(item.text, state) for item in payload.tickets]
    return PredictBatchResponse(predictions=predictions, count=len(predictions))


def test_predict_batch_success() -> None:
    with TestClient(app) as client:
        res = client.post(
            "/predict-batch",
            json={
                "tickets": [
                    {"text": "I was charged twice"},
                    {"text": "App keeps crashing"},
                ]
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["count"] == 2
        assert body["predictions"][0]["category"] == "Billing"
        assert body["predictions"][1]["category"] == "Technical"


def test_predict_batch_empty_list_422() -> None:
    with TestClient(app) as client:
        res = client.post("/predict-batch", json={"tickets": []})
        assert res.status_code == 422