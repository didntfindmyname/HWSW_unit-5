"""
Heart Health Monitoring System — FastAPI Backend
Serves heart disease predictions from a trained sklearn pipeline.
"""

import os
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Load trained model ────────────────────────────────────────────────
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl"),
)

model = None


def load_model():
    """Load model lazily on first request (allows health check before model exists)."""
    global model
    if model is None:
        model = joblib.load(MODEL_PATH)
    return model


# ── Pydantic schemas ──────────────────────────────────────────────────
class HeartFeatures(BaseModel):
    age: int = Field(..., ge=1, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="Sex (0=Female, 1=Male)")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0-3)")
    trestbps: int = Field(..., ge=50, le=300, description="Resting blood pressure (mm Hg)")
    chol: int = Field(..., ge=50, le=600, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (0/1)")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)")
    thalach: int = Field(..., ge=50, le=250, description="Max heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina (0/1)")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="ST depression induced by exercise")


class PredictionResponse(BaseModel):
    prediction: int
    probability: float


# ── FastAPI application ───────────────────────────────────────────────
app = FastAPI(
    title="Heart Health Monitoring API",
    description="Predicts heart disease risk from patient clinical features.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    """Liveness / readiness probe."""
    return {"status": "healthy", "service": "heart-health-api"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HeartFeatures):
    """Return heart disease prediction and probability."""
    mdl = load_model()

    input_array = np.array([[
        features.age,
        features.sex,
        features.cp,
        features.trestbps,
        features.chol,
        features.fbs,
        features.restecg,
        features.thalach,
        features.exang,
        features.oldpeak,
    ]])

    prediction = int(mdl.predict(input_array)[0])
    probability = float(mdl.predict_proba(input_array)[0][1])

    return PredictionResponse(prediction=prediction, probability=round(probability, 4))
