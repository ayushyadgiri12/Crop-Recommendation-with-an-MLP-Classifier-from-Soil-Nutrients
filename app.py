import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Crop Advisor", page_icon="🌱", layout="centered")
st.title("🌱 Soil-based Crop Advisor")
st.caption("Machine Learning Fundamentals | Case Study 174")

MODEL_PATH = Path(__file__).parent / "crop_mlp_pipeline.joblib"
FEATURES = ["N", "P", "K", "ph", "rainfall", "temperature"]
TRAIN_RANGES = {"N": (0, 200), "P": (0, 200), "K": (0, 200),
                "ph": (3, 10), "rainfall": (10, 300), "temperature": (5, 45)}

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
st.write("Enter the soil nutrient levels and local weather conditions.")
with st.form("crop_inputs"):
    left, right = st.columns(2)
    with left:
        n = st.number_input("Nitrogen (N)", min_value=0.0, max_value=250.0, value=80.0, step=1.0)
        p = st.number_input("Phosphorus (P)", min_value=0.0, max_value=250.0, value=40.0, step=1.0)
        k = st.number_input("Potassium (K)", min_value=0.0, max_value=250.0, value=40.0, step=1.0)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
    with right:
        rainfall = st.slider("Rainfall (mm)", min_value=0, max_value=350, value=100)
        temperature = st.number_input("Temperature (°C)", min_value=-5.0, max_value=55.0, value=25.0, step=0.5)
    submitted = st.form_submit_button("Recommend crops")

if submitted:
    values = {"N": n, "P": p, "K": k, "ph": ph, "rainfall": rainfall, "temperature": temperature}
    if not 3 <= ph <= 10:
        st.error("Invalid soil pH. This app accepts pH values from 3 to 10.")
    else:
        out_of_range = [key for key, val in values.items()
                        if val < TRAIN_RANGES[key][0] or val > TRAIN_RANGES[key][1]]
        if out_of_range:
            st.warning("Values outside the synthetic training-data range: " + ", ".join(out_of_range)
                       + ". Predictions may be unreliable.")
        row = pd.DataFrame([values], columns=FEATURES)
        scores = model.predict_proba(row)[0]
        class_names = model.named_steps["mlp"].classes_
        best = np.argsort(scores)[::-1][:3]
        result = pd.DataFrame({
            "Recommended crop": class_names[best],
            "Model probability": [f"{scores[i] * 100:.2f}%" for i in best]
        })
        st.subheader("Top 3 crop suggestions")
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.caption("Probabilities are model scores, not guaranteed chances of crop success.")

st.info("Advisory only: verify recommendations with local soil tests, seasonal forecasts, "
        "irrigation availability, and advice from an agricultural expert.")
