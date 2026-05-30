import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Wine Quality Predictor", page_icon="🍷", layout="centered")

st.title("🍷 Wine Quality Prediction App")
st.write("Enter the wine's chemical properties below to predict its quality.")
st.markdown("---")

feature_names = [
    "Alcohol (%)",
    "Malic Acid (g/L)",
    "Ash (g/L)",
    "Alcalinity of Ash (mEq/L)",
    "Magnesium (mg/L)",
    "Total Phenols (g/L)",
    "Flavanoids (g/L)",
    "Nonflavanoid Phenols (g/L)",
    "Proanthocyanins (g/L)",
    "Color Intensity",
    "Hue",
    "OD280/OD315 of Diluted Wines",
    "Proline (mg/L)"
]

default_values = [14.23, 1.71, 2.43, 15.6, 127.0, 2.80, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]

inputs = []

col1, col2 = st.columns(2)

for i, (feature, default) in enumerate(zip(feature_names, default_values)):
    if i % 2 == 0:
        with col1:
            value = st.number_input(feature, value=default, format="%.2f")
    else:
        with col2:
            value = st.number_input(feature, value=default, format="%.2f")
    inputs.append(value)

st.markdown("---")

if st.button("🔍 Predict Wine Quality", use_container_width=True):
    input_array = np.array([inputs])
    scaled_input = scaler.transform(input_array)
    prediction = model.predict(scaled_input)

    if prediction[0] == 1:
        st.success("✅ **Premium Wine Quality Detected!**")
        st.balloons()
    else:
        st.warning("⚠️ **Standard Wine Quality**")

st.markdown("---")
st.caption("MLOps Course Project | Wine Quality Prediction using SVM (Polynomial Kernel) | Kotha Ashwin | PRN: 230200022")
