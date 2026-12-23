# AI for Green Plates
### Predicting and Explaining CO₂ Emissions in Global Agri-Food Systems

An end-to-end machine learning API built with **FastAPI**, **scikit-learn**, and **XGBoost** that predicts total agri-food CO₂ emissions, classifies emission intensity into **Low**, **Medium**, or **High** tiers, calculates how far a country is from the next tier, and ranks the top contributing emission drivers per prediction.

## Key Features
* **Quantified Emission Forecasting:** Predicts continuous `total_emission` (kt CO₂) rather than only a class label, enabling year-over-year tracking and climate-finance reporting.
* **Tier Classification & Threshold Gap:** Maps predictions to `Low` (< 6,911.23), `Medium` (6,911.23 – 21,785.80), or `High` (≥ 21,785.80) using tertile thresholds computed strictly from the training set, and reports `distance_to_next_tier`.
* **Per-Prediction Explainability:** Ranks the largest emission sources (e.g., *Manure left on Pasture*, *Savanna fires*, *Rice Cultivation*, *Food Transport*, *Fertilizers Manufacturing*) with their percentage share for each request.

## Dataset
* Source: [Kaggle – Agri-Food CO₂ Emission Dataset](https://www.kaggle.com/datasets/alessandrolobello/agri-food-co2-emission-dataset-forecasting-ml)
* Size: 6,965 rows, 31 columns (236 countries/areas, 1990–2020)

## Modeling Results
Four regressors were compared on a 60/20/20 train/validation/test split (with `LabelEncoder` and tier thresholds fit strictly on the training set):

| Model | Val RMSE | Val MAE | Val R² |
| --- | ---: | ---: | ---: |
| **Linear Regression** | **0.20** | **0.17** | **1.0000** |
| XGBoost | 17,849.48 | 4,079.45 | 0.9952 |
| Random Forest | 21,965.62 | 4,744.59 | 0.9927 |
| Decision Tree | 38,943.16 | 6,950.89 | 0.9772 |

**Test Performance (Linear Regression):** RMSE `0.20` | MAE `0.17` | R² `1.0000` | Tier Accuracy `100%`

> **Analytical Note:** `total_emission` in this dataset is effectively the sum of the 23 component emission columns, which is why Linear Regression recovers an exact fit (`~1/23 ≈ 0.0435` normalized weight per emission column). To provide meaningful explanations rather than uniform global weights, the API ranks each prediction's actual largest emission sources dynamically.

## Project Structure
```text
AI-for-Green-Plates/
├── data/Agrofood_co2_emission.csv
├── models/
│   ├── model.joblib
│   ├── area_encoder.joblib
│   └── metadata.json
├── Notebook.ipynb
├── train.py
├── app.py
├── requirements.txt
└── README.md


## Quickstart

### 1. Create a virtual environment & install dependencies
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install pandas numpy scikit-learn xgboost fastapi uvicorn pydantic joblib
```

### 2. Train the model
```bash
python train.py
```

### 3. Run the API
```bash
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation.

## API Endpoints
* `GET /health` — Service status and active model name.
* `GET /model-info` — Test metrics, tier thresholds, and valid feature names.
* `POST /predict` — Returns predicted CO₂ emission, tier, distance to next tier, and top drivers.

### Example Request
```json
{
  "Area": "Nigeria",
  "Year": 2020,
  "features": {
    "Savanna fires": 4200,
    "Rice Cultivation": 3100,
    "Manure left on Pasture": 5800,
    "Food Transport": 1200,
    "Fertilizers Manufacturing": 950
  },
  "top_n_drivers": 5
}
```

### Example Response
```json
{
  "area": "Nigeria",
  "year": 2020,
  "predicted_total_emission": 15249.91,
  "emission_tier": "Medium",
  "thresholds": {
    "low_max": 6911.2323,
    "high_min": 21785.7968
  },
  "distance_to_next_tier": 6535.89,
  "top_drivers": [
    { "source": "Manure left on Pasture", "emission_value": 5800, "share_percent": 38.03 },
    { "source": "Savanna fires", "emission_value": 4200, "share_percent": 27.54 },
    { "source": "Rice Cultivation", "emission_value": 3100, "share_percent": 20.33 },
    { "source": "Food Transport", "emission_value": 1200, "share_percent": 7.87 },
    { "source": "Fertilizers Manufacturing", "emission_value": 950, "share_percent": 6.23 }
  ]
}
```

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-for-green-plates.streamlit.app)