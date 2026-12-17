from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
bundle = joblib.load(BASE / "crop_model.pkl")
model, encoder, columns = bundle["model"], bundle["encoder"], bundle["columns"]

REGIONS = {
    "Aswan": "Upper Egypt", "Assiut": "Upper Egypt", "Qena": "Upper Egypt", "Sohag": "Upper Egypt",
    "Fayoum": "Middle Egypt", "Minya": "Middle Egypt", "Giza": "Greater Cairo",
    "Beheira": "Delta/Desert fringe", "Ismailia": "Canal/Desert fringe",
    "Dakahlia": "Delta", "Gharbia": "Delta", "Kafr El-Sheikh": "Delta",
    "Menoufia": "Delta", "Sharqia": "Delta",
}
SOILS = ["Clay", "Clay (saline)", "Clay loam", "Loam", "Sandy", "Sandy loam", "Silty clay"]
MONTHS = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]  # months that exist in the training data


class Sample(BaseModel):
    governorate: Literal[tuple(REGIONS)]
    month: int = Field(ge=1, le=12)
    soil_texture: Literal[tuple(SOILS)]
    N: float = Field(ge=0)
    P: float = Field(ge=0)
    K: float = Field(ge=0)
    pH: float = Field(ge=0, le=14)
    EC_dS_per_m: float = Field(ge=0)
    organic_matter_pct: float = Field(ge=0, le=100)
    temperature: float
    temp_max: float
    temp_min: float
    humidity: float = Field(ge=0, le=100)
    rainfall: float = Field(ge=0)


app = FastAPI(title="Egypt Crop Recommendation API")
# Replace "*" with the website domain in production
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def health():
    return {"status": "ok"}


@app.get("/options")
def options():
    return {"governorates": list(REGIONS), "soil_textures": SOILS, "months": MONTHS}


@app.post("/predict")
def predict(sample: Sample):
    if sample.month not in MONTHS:
        raise HTTPException(422, "No training data for this month")
    data = sample.model_dump()
    data["region"] = REGIONS[sample.governorate]
    proba = model.predict_proba(pd.DataFrame([data])[columns])[0]
    best = proba.argsort()[::-1][:3]
    return {"recommendations": [
        {"crop": str(encoder.classes_[i]), "score": round(float(proba[i]), 4)} for i in best
    ]}
