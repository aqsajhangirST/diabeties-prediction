"""
FastAPI backend — run AFTER train_and_save.py:
  uvicorn app:app --reload --port 8000
"""

import json
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ── Startup ──────────────────────────────────────────────────────────────────
if not Path("model/best_model.pkl").exists():
    raise RuntimeError("model/ artefacts not found — run train_and_save.py first")

model  = joblib.load("model/best_model.pkl")
scaler = joblib.load("model/scaler.pkl")

with open("model/results.json") as f:
    model_data = json.load(f)

app = FastAPI(title="Diabetes Prediction API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schema ────────────────────────────────────────────────────────────────────
class PatientData(BaseModel):
    pregnancies:        float = Field(..., ge=0,  le=20,   example=3)
    glucose:            float = Field(..., ge=0,  le=300,  example=117)
    blood_pressure:     float = Field(..., ge=0,  le=150,  example=72)
    skin_thickness:     float = Field(..., ge=0,  le=100,  example=23)
    insulin:            float = Field(..., ge=0,  le=900,  example=30)
    bmi:                float = Field(..., ge=0,  le=70,   example=32.0)
    diabetes_pedigree:  float = Field(..., ge=0,  le=3,    example=0.372)
    age:                float = Field(..., ge=21, le=90,   example=29)

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/api/results")
def get_results():
    return model_data

@app.post("/api/predict")
def predict(data: PatientData):
    features = np.array([[
        data.pregnancies, data.glucose, data.blood_pressure,
        data.skin_thickness, data.insulin, data.bmi,
        data.diabetes_pedigree, data.age,
    ]])
    scaled = scaler.transform(features)
    pred   = int(model.predict(scaled)[0])
    prob   = float(model.predict_proba(scaled)[0][1])

    if prob >= 0.70:
        risk = "High"
    elif prob >= 0.40:
        risk = "Moderate"
    else:
        risk = "Low"

    return {
        "prediction":  pred,
        "probability": round(prob, 4),
        "label":       "Diabetic" if pred == 1 else "Non-Diabetic",
        "risk_level":  risk,
    }

# ── Serve frontend last so API routes take priority ───────────────────────────
app.mount("/", StaticFiles(directory="static", html=True), name="static")
