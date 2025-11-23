import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# ============================================================
# Custom Transformer (required for loading your trained models)
# ============================================================
class DynamicSelectKBest(BaseEstimator, TransformerMixin):
    def __init__(self, score_func, feature_names=None, k=10):
        self.score_func = score_func
        self.feature_names = feature_names
        self.k = k

    def fit(self, X, y):
        X_array, y_array = np.asarray(X), np.asarray(y)
        scores, _ = self.score_func(X_array, y_array)
        scores = np.nan_to_num(scores)
        self.scores = scores

        if isinstance(self.k, str) and self.k == "best":
            self.k_ = X_array.shape[1]
        elif isinstance(self.k, float) and (0 < self.k <= 1):
            self.k_ = max(1, int(self.k * X_array.shape[1]))
        elif isinstance(self.k, int):
            self.k_ = min(self.k, X_array.shape[1])
        else:
            raise ValueError("Invalid value for k.")

        self.indices = np.argsort(scores)[-self.k_:]
        return self

    def transform(self, X):
        X_array = np.asarray(X)
        return X_array[:, self.indices]

# ============================================================
# Load Saved Models
# ============================================================
rf_model = joblib.load("rf.joblib")
dt_model = joblib.load("dtree.joblib")

# ============================================================
# Streamlit UI
# ============================================================
st.set_page_config(page_title="Haryana AQI Predictor", layout="wide")

# Header
st.markdown(
    """
    <div style="background: linear-gradient(to right, #0e6ba8, #2e8bc0); padding: 20px; border-radius: 10px;">
        <h1 style="color: white; text-align: center;">🌾 Haryana AQI Prediction App</h1>
        <p style="color: white; text-align: center;">Predict Air Quality Index using Weather, Crop Phase & Fire Hotspot Data</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("### 📥 Enter Input Values")

# ============================================================
# Input Section with Columns
# ============================================================
col1, col2 = st.columns(2)

with col1:
    district = st.selectbox("District", ["Karnal", "Kurukshetra", "Sonipat"])
    crop_type = st.text_input("Crop Type (e.g., Wheat, Rice, Mustard)")
    phase = st.selectbox("Crop Phase", ["growing", "sowing", "harvest"])

with col2:
    temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, step=0.1)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, step=0.1)
    windspeed = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=200.0, step=0.1)
    fire_count = st.number_input("Fire Count", min_value=0, max_value=500, step=1)

# ============================================================
# Model Selection
# ============================================================
st.write("### 🤖 Select Model")
model_choice = st.radio(
    "",
    ["Random Forest", "Decision Tree"],
    horizontal=True
)

# ============================================================
# Encoding (same as training)
# ============================================================
district_map = {"Karnal": [1, 0, 0],
                "Kurukshetra": [0, 1, 0],
                "Sonipat": [0, 0, 1]}

phase_map = {"sowing": 0, "growing": 1, "harvest": 2}

input_data = pd.DataFrame([[
    temp,
    humidity,
    windspeed,
    fire_count,
    phase_map[phase],
    *district_map[district],
    crop_type
]], columns=[
    "temp", "humidity", "windspeed", "fire_count", "phase",
    "district_Karnal", "district_Kurukshetra", "district_Sonipat",
    "crop_type"
])

# ============================================================
# Prediction Button
# ============================================================
st.markdown("---")
center = st.container()
with center:
    if st.button("🔮 Predict AQI", use_container_width=True):
        if model_choice == "Random Forest":
            pred = rf_model.predict(input_data)[0]
        else:
            pred = dt_model.predict(input_data)[0]

        st.markdown(
            f"""
            <div style="background:#e8f4f8; padding:20px; border-radius:10px; text-align:center;">
                <h2 style="color:#0e6ba8;">Predicted AQI: <b>{pred:.2f}</b></h2>
            </div>
            """,
            unsafe_allow_html=True
        )
