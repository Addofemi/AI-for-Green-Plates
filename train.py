import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

# Relative paths so the script works across Windows, Linux, and Docker
DATA_PATH = Path("data/Agrofood_co2_emission.csv")
MODELS_DIR = Path("models")

# Target column to predict (continuous CO2 emissions)
TARGET_COL = "total_emission"

# Drop gender-split population columns that are redundant with Rural/Urban population
DROP_COLS = ["Total Population - Male", "Total Population - Female"]


def evaluate_predictions(y_true, y_pred):
    """Compute RMSE, MAE, and R² for regression predictions."""
    # Use np.sqrt instead of squared=False for compatibility with scikit-learn 1.7+
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 2), "mae": round(mae, 2), "r2": round(r2, 4)}


def classify_emission(value, low_threshold, high_threshold):
    """Map a continuous CO2 emission value into Low, Medium, or High tiers."""
    if value < low_threshold:
        return "Low"
    if value < high_threshold:
        return "Medium"
    return "High"


def main():
    # Ensure the dataset exists before attempting to load it
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH.resolve()}")

    # Load dataset and remove redundant columns (ignoring any already missing)
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[col for col in DROP_COLS if col in df.columns])

    # Define input features (every column except the target)
    feature_cols = [col for col in df.columns if col != TARGET_COL]
    cat_col = "Area"
    num_cols = [col for col in feature_cols if col != cat_col]

    # Fill missing country names with "Unknown" and missing numeric emission fields with 0.0
    # (0.0 assumes unrecorded activity contributes zero reported emissions, matching your notebook)
    df[cat_col] = df[cat_col].fillna("Unknown").astype(str)
    df[num_cols] = df[num_cols].fillna(0.0)

    # Split into 60% train, 20% validation, 20% test BEFORE fitting any encoder or thresholds
    # to prevent data leakage from validation/test sets into training
    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
    df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=42)

    # Fit LabelEncoder strictly on training countries, reserving "Unknown" for unseen countries
    le = LabelEncoder()
    train_areas = df_train[cat_col].tolist()
    if "Unknown" not in train_areas:
        train_areas.append("Unknown")
    le.fit(sorted(set(train_areas)))
    known_areas = set(le.classes_)

    def encode_area(series):
        """Encode known countries as integers and map any unseen country to 'Unknown'."""
        safe = series.where(series.isin(known_areas), "Unknown")
        return le.transform(safe)

    # Build feature matrices and apply the fitted country encoder
    X_train = df_train[feature_cols].copy()
    X_val = df_val[feature_cols].copy()
    X_test = df_test[feature_cols].copy()

    X_train[cat_col] = encode_area(X_train[cat_col])
    X_val[cat_col] = encode_area(X_val[cat_col])
    X_test[cat_col] = encode_area(X_test[cat_col])

    # Extract target arrays (continuous total_emission values)
    y_train = df_train[TARGET_COL].values
    y_val = df_val[TARGET_COL].values
    y_test = df_test[TARGET_COL].values

    # Compute Low / Medium / High tertile thresholds (33rd & 67th percentiles) from training targets only
    low_threshold = float(np.quantile(y_train, 1 / 3))
    high_threshold = float(np.quantile(y_train, 2 / 3))

    # Candidate regression models to compare on the validation set
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
    }

    print("\n--- Validation Results ---")
    results = {}
    best_name = None
    best_rmse = float("inf")
    best_model = None

    # Train each candidate model and select the one with the lowest validation RMSE
    for name, model in models.items():
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        metrics = evaluate_predictions(y_val, val_pred)
        
        results[name] = metrics
        print(f"{name:18s} | RMSE: {metrics['rmse']:>10.2f} | MAE: {metrics['mae']:>10.2f} | R2: {metrics['r2']:.4f}")

        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_name = name
            best_model = model

    # Evaluate the winning model once on the held-out test set
    test_pred = best_model.predict(X_test)
    test_metrics = evaluate_predictions(y_test, test_pred)

    # Measure how accurately the regression predictions map into Low/Medium/High tiers
    true_classes = [classify_emission(v, low_threshold, high_threshold) for v in y_test]
    pred_classes = [classify_emission(v, low_threshold, high_threshold) for v in test_pred]
    tier_accuracy = float(np.mean([t == p for t, p in zip(true_classes, pred_classes)]))

    print(f"\nBest Model: {best_name}")
    print(f"Test Metrics -> RMSE: {test_metrics['rmse']:.2f} | MAE: {test_metrics['mae']:.2f} | R2: {test_metrics['r2']:.4f}")
    print(f"Test Tier Accuracy (Low/Medium/High): {tier_accuracy:.4f}")
    print(f"Thresholds -> Low < {low_threshold:.2f} | Medium < {high_threshold:.2f} | High >= {high_threshold:.2f}")

    # Extract sorted global feature importances for explainability in the API
    feature_importances = {}
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        feature_importances = {
            col: round(float(score), 6)
            for col, score in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
        }
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_)
        total = float(np.sum(importances)) or 1.0
        feature_importances = {
            col: round(float(score / total), 6)
            for col, score in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
        }

    # Create models/ directory if it does not exist and persist the model + encoder
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "model.joblib")
    joblib.dump(le, MODELS_DIR / "area_encoder.joblib")

    # Save feature schema, thresholds, metrics, and importances for the API to consume
    metadata = {
        "best_model": best_name,
        "feature_columns": feature_cols,
        "numeric_columns": num_cols,
        "categorical_column": cat_col,
        "known_areas": sorted(known_areas),
        "thresholds": {
            "low_max": round(low_threshold, 4),
            "high_min": round(high_threshold, 4),
        },
        "validation_results": results,
        "test_metrics": test_metrics,
        "test_tier_accuracy": round(tier_accuracy, 4),
        "feature_importances": feature_importances,
    }

    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved artifacts to models/: model.joblib, area_encoder.joblib, metadata.json")
    print("\nTop 5 global emission drivers:")
    for col, score in list(feature_importances.items())[:5]:
        print(f"  - {col}: {score:.4f}")


if __name__ == "__main__":
    main()