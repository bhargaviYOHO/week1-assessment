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


def _load_artifact(candidates: list[Path]) -> Any:
    for path in candidates:
        if path.exists():
            return joblib.load(path)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.category_model = _load_artifact(
        [
            MODEL_DIR / "tfidf_logreg_category.joblib",
            MODEL_DIR / "category_model.joblib",
        ]
    )
    app.state.priority_model = _load_artifact(
        [
            MODEL_DIR / "tfidf_logreg_priority.joblib",
            MODEL_DIR / "priority_model.joblib",
        ]
    )
    yield


app = FastAPI(title="Customer Support Ticket Classifier", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "category_model_loaded": getattr(app.state, "category_model", None) is not None,
        "priority_model_loaded": getattr(app.state, "priority_model", None) is not None,
    }


def _predict_label(model: Any, text: str, fallback: str) -> tuple[str, float]:
    if model is None:
        return fallback, 0.0

    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba([text])[0], dtype=float)
        idx = int(np.argmax(probs))
        classes = getattr(model, "classes_", None)
        label = str(classes[idx]) if classes is not None else fallback
        return label, float(probs[idx])

    pred = model.predict([text])[0]
    return str(pred), 1.0


@app.post("/predict")
def predict(payload: PredictRequest) -> dict[str, Any]:
    category, cat_conf = _predict_label(
        getattr(app.state, "category_model", None),
        payload.text,
        "General",
    )
    priority, pri_conf = _predict_label(
        getattr(app.state, "priority_model", None),
        payload.text,
        "Medium",
    )
    confidence = round(min(cat_conf, pri_conf) if (cat_conf and pri_conf) else max(cat_conf, pri_conf), 4)
    return {
        "category": category,
        "priority": priority,
        "confidence": confidence,
    }


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"


def test_predict_charged_twice_expected_output():
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "I was charged twice"})
        assert response.status_code == 200
        data = response.json()
        assert data["category"].lower() == "billing"
        assert data["priority"].lower() in {"low", "medium", "high", "urgent"}
        assert 0.0 <= data["confidence"] <= 1.0


def test_predict_empty_text_returns_422():
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "   "})
        assert response.status_code == 422


def test_predict_missing_text_returns_422():
    with TestClient(app) as client:
        response = client.post("/predict", json={})
        assert response.status_code == 422