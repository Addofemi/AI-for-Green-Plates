import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Page setup
st.set_page_config(
    page_title="AI for Green Plates",
    page_icon="🌱",
    layout="wide",
)

DATA_PATH = Path("data/Agrofood_co2_emission.csv")
MODELS_DIR = Path("models")
NON_EMISSION_COLS = {
    "Area",
    "Year",
    "Rural population",
    "Urban population",
    "Average Temperature °C",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "model.joblib")
    area_encoder = joblib.load(MODELS_DIR / "area_encoder.joblib")
    with open(MODELS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, area_encoder, metadata


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH).fillna(0.0)


def classify_tier(value: float, low_max: float, high_min: float) -> str:
    if value < low_max:
        return "Low"
    if value < high_min:
        return "Medium"
    return "High"


def distance_to_next(value: float, tier: str, low_max: float, high_min: float):
    if tier == "Low":
        return f"{low_max - value:,.2f} kt below Medium"
    if tier == "Medium":
        return f"{high_min - value:,.2f} kt below High"
    return "Already in High tier"


model, area_encoder, metadata = load_artifacts()
df = load_dataset()

FEATURE_COLS = metadata["feature_columns"]
KNOWN_AREAS = set(metadata["known_areas"])
LOW_MAX = float(metadata["thresholds"]["low_max"])
HIGH_MIN = float(metadata["thresholds"]["high_min"])

st.title("🌱 AI for Green Plates")
st.caption(
    "Interactive Agri-Food CO₂ Emission Simulator — forecast emissions, check intensity tiers, "
    "and test policy 'what-if' scenarios."
)

# Sidebar controls for country & year selection
st.sidebar.header("1. Select Country & Year")
areas = sorted(df["Area"].astype(str).unique())
default_idx = areas.index("Nigeria") if "Nigeria" in areas else 0
selected_area = st.sidebar.selectbox("Country / Area", areas, index=default_idx)

area_df = df[df["Area"] == selected_area].sort_values("Year")
years = sorted(area_df["Year"].astype(int).unique(), reverse=True)
selected_year = st.sidebar.selectbox("Reference Year", years, index=0)

baseline_row = area_df[area_df["Year"] == selected_year].iloc[0].to_dict()

# Key agricultural levers for interactive sliders
key_levers = [
    "Manure left on Pasture",
    "Savanna fires",
    "Rice Cultivation",
    "Manure Management",
    "Food Transport",
    "Fertilizers Manufacturing",
    "Crop Residues",
    "On-farm energy use",
]
available_levers = [col for col in key_levers if col in FEATURE_COLS]

st.sidebar.header("2. Simulate Emission Levers")
st.sidebar.write("Adjust key sources (kt CO₂) to test reduction scenarios:")

adjusted_row = {col: float(baseline_row.get(col, 0.0)) for col in FEATURE_COLS if col != "Area"}
adjusted_row["Year"] = float(selected_year)

for lever in available_levers:
    base_val = float(baseline_row.get(lever, 0.0))
    max_val = max(base_val * 2.0, 5000.0)
    adjusted_row[lever] = st.sidebar.slider(
        label=lever,
        min_value=0.0,
        max_value=float(round(max_val, 0)),
        value=float(round(base_val, 0)),
        step=50.0,
    )

# Encode country safely
safe_area = selected_area if selected_area in KNOWN_AREAS else "Unknown"
model_row = dict(adjusted_row)
model_row["Area"] = int(area_encoder.transform([safe_area])[0])

X_input = pd.DataFrame([model_row], columns=FEATURE_COLS)
predicted_total = float(model.predict(X_input)[0])
baseline_total = float(baseline_row.get("total_emission", predicted_total))
delta_total = predicted_total - baseline_total
tier = classify_tier(predicted_total, LOW_MAX, HIGH_MIN)

# Top summary KPI cards
col1, col2, col3 = st.columns(3)
col1.metric(
    label="Predicted Total Emissions (kt CO₂)",
    value=f"{predicted_total:,.2f}",
    delta=f"{delta_total:,.2f} vs baseline",
    delta_color="inverse",
)
tier_badge = {"Low": "🟢 Low", "Medium": "🟡 Medium", "High": "🔴 High"}[tier]
col2.metric(label="Emission Intensity Tier", value=tier_badge)
col3.metric(
    label="Distance to Next Tier",
    value=distance_to_next(predicted_total, tier, LOW_MAX, HIGH_MIN),
)

st.divider()

# Top emission drivers chart
st.subheader(f"Top Emission Drivers — {selected_area} ({selected_year})")
emission_items = [
    {"Source": col, "Emissions (kt CO₂)": float(adjusted_row[col])}
    for col in FEATURE_COLS
    if col not in NON_EMISSION_COLS and adjusted_row[col] != 0.0
]

if emission_items:
    drivers_df = pd.DataFrame(emission_items)
    drivers_df["abs_val"] = drivers_df["Emissions (kt CO₂)"].abs()
    drivers_df = drivers_df.sort_values("abs_val", ascending=False).head(8)
    total_abs = drivers_df["abs_val"].sum()
    drivers_df["Share (%)"] = (drivers_df["abs_val"] / total_abs * 100).round(2)

    left, right = st.columns([3, 2])
    with left:
        st.bar_chart(drivers_df.set_index("Source")["Emissions (kt CO₂)"])
    with right:
        st.dataframe(
            drivers_df[["Source", "Emissions (kt CO₂)", "Share (%)"]],
            use_container_width=True,
            hide_index=True,
        )
else:
    st.info("All emission drivers are currently set to 0.")

st.caption(
    f"Tier thresholds (from training set): Low < {LOW_MAX:,.2f} | "
    f"Medium < {HIGH_MIN:,.2f} | High ≥ {HIGH_MIN:,.2f} kt CO₂"
)