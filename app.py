import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODELS_DIR = Path("models")
NON_EMISSION_COLS = {
    "Area",
    "Year",
    "Rural population",
    "Urban population",
    "Average Temperature °C",
}

# Load trained artifacts once at startup
try:
    model = joblib.load(MODELS_DIR / "model.joblib")
    area_encoder = joblib.load(MODELS_DIR / "area_encoder.joblib")
    with open(MODELS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
except FileNotFoundError as exc:
    raise RuntimeError(
        "Model artifacts not found. Run `python train.py` before starting the API."
    ) from exc

FEATURE_COLS: List[str] = metadata["feature_columns"]
KNOWN_AREAS = set(metadata["known_areas"])
LOW_MAX = float(metadata["thresholds"]["low_max"])
HIGH_MIN = float(metadata["thresholds"]["high_min"])

app = FastAPI(
    title="AI for Green Plates API",
    description=(
        "Predicts agri-food CO2 emissions, classifies emission intensity "
        "(Low, Medium, High), and explains the top contributing drivers."
    ),
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    Area: str = Field(default="Nigeria", description="Country or area name")
    Year: int = Field(default=2020, ge=1960, le=2100)
    # Any omitted emission/population column defaults to 0.0 so callers can send partial payloads
    features: Dict[str, float] = Field(
        default_factory=dict,
        description="Key-value map of dataset feature names to numeric values.",
    )
    top_n_drivers: int = Field(default=5, ge=1, le=10)


class DriverItem(BaseModel):
    source: str
    emission_value: float
    share_percent: Optional[float]


class PredictionResponse(BaseModel):
    area: str
    year: int
    predicted_total_emission: float
    emission_tier: str
    thresholds: Dict[str, float]
    distance_to_next_tier: Optional[float]
    top_drivers: List[DriverItem]


def classify_tier(value: float) -> str:
    if value < LOW_MAX:
        return "Low"
    if value < HIGH_MIN:
        return "Medium"
    return "High"


def distance_to_next_tier(value: float, tier: str) -> Optional[float]:
    """Return how many kt CO2 away the prediction is from moving up a tier."""
    if tier == "Low":
        return round(LOW_MAX - value, 2)
    if tier == "Medium":
        return round(HIGH_MIN - value, 2)
    return None  # Already in the highest tier


@app.get("/health")
def health_check():
    return {"status": "ok", "model": metadata["best_model"]}


@app.get("/model-info")
def model_info():
    return {
        "best_model": metadata["best_model"],
        "test_metrics": metadata["test_metrics"],
        "test_tier_accuracy": metadata["test_tier_accuracy"],
        "thresholds": metadata["thresholds"],
        "expected_features": FEATURE_COLS,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    # Start with 0.0 for all numeric columns, then overlay user-provided values
    row = {col: 0.0 for col in FEATURE_COLS if col != "Area"}
    row["Year"] = float(payload.Year)

    for key, value in payload.features.items():
        if key not in FEATURE_COLS:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown feature '{key}'. Call GET /model-info to see valid names.",
            )
        row[key] = float(value)

    # Encode country name safely (map unseen countries to "Unknown")
    safe_area = payload.Area if payload.Area in KNOWN_AREAS else "Unknown"
    row["Area"] = int(area_encoder.transform([safe_area])[0])

    # Build a single-row DataFrame preserving exact training column order
    X_input = pd.DataFrame([row], columns=FEATURE_COLS)
    predicted_value = float(model.predict(X_input)[0])
    tier = classify_tier(predicted_value)

    # Rank per-prediction top contributing emission sources by absolute value
    emission_entries = [
        (col, float(row[col]))
        for col in FEATURE_COLS
        if col not in NON_EMISSION_COLS and row[col] != 0.0
    ]
    emission_entries.sort(key=lambda item: abs(item[1]), reverse=True)

    denom = sum(abs(v) for _, v in emission_entries)
    top_drivers = [
        DriverItem(
            source=col,
            emission_value=round(val, 2),
            share_percent=round((abs(val) / denom) * 100, 2) if denom > 0 else None,
        )
        for col, val in emission_entries[: payload.top_n_drivers]
    ]

    return PredictionResponse(
        area=payload.Area,
        year=payload.Year,
        predicted_total_emission=round(predicted_value, 2),
        emission_tier=tier,
        thresholds=metadata["thresholds"],
        distance_to_next_tier=distance_to_next_tier(predicted_value, tier),
        top_drivers=top_drivers,
    )