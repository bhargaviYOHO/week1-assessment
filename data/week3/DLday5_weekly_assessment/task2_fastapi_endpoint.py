from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., description="Customer support ticket text")

    @field_validator("text")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty")
        return cleaned


class PredictResponse(BaseModel):
    category: str
    priority: str
    confidence: float


def _load_model_if_exists(paths: list[Path]) -> Any | None:
    for path in paths:
        if path.exists():
            return joblib.load(path)
    return None


def _heuristic_predict(text: str) -> tuple[str, str, float]:
    lowered = text.lower()
    if any(word in lowered for word in ("charged", "billing", "invoice", "refund", "card")):
        return "Billing", "High", 0.93
    if any(word in lowered for word in ("crash", "error", "bug", "export", "login")):
        return "Technical", "High", 0.89
    if any(word in lowered for word in ("password", "account", "email", "profile")):
        return "Account", "Medium", 0.85
    return "General", "Low", 0.78


def _predict_with_model(model: Any, text: str) -> tuple[str, float]:
    pred = str(model.predict([text])[0])
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba([text])[0], dtype=float)
        conf = float(np.max(probs))
    else:
        conf = 0.93
    return pred.title(), round(conf, 2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.category_model = _load_model_if_exists(
        [
            MODEL_DIR / "tfidf_logreg_category_part2.joblib",
            MODEL_DIR / "tfidf_logreg_category.joblib",
        ]
    )
    app.state.priority_model = _load_model_if_exists(
        [
            MODEL_DIR / "tfidf_logreg_priority.joblib",
        ]
    )
    yield
    app.state.category_model = None
    app.state.priority_model = None


app = FastAPI(
    title="Customer Support Ticket Classifier API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    cat_loaded = getattr(app.state, "category_model", None) is not None
    prio_loaded = getattr(app.state, "priority_model", None) is not None
    return {
        "status": "ok",
        "models_loaded": cat_loaded and prio_loaded,
        "mode": "joblib" if (cat_loaded and prio_loaded) else "fallback",
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    cat_model = getattr(app.state, "category_model", None)
    prio_model = getattr(app.state, "priority_model", None)

    if cat_model is not None and prio_model is not None:
        category, cat_conf = _predict_with_model(cat_model, payload.text)
        priority, prio_conf = _predict_with_model(prio_model, payload.text)
        confidence = round(min(cat_conf, prio_conf), 2)
    else:
        category, priority, confidence = _heuristic_predict(payload.text)

    return PredictResponse(
        category=category,
        priority=priority,
        confidence=confidence,
    )


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_predict_charged_twice_expected_output():
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "I was charged twice"})
        assert response.status_code == 200
        data = response.json()
        assert data["category"] == "Billing"
        assert data["priority"] in {"Low", "Medium", "High", "Urgent"}
        assert 0.0 <= data["confidence"] <= 1.0


def test_predict_empty_text_returns_422():
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "   "})
        assert response.status_code == 422


def test_predict_missing_text_returns_422():
    with TestClient(app) as client:
        response = client.post("/predict", json={})
        assert response.status_code == 422