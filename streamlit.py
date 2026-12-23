
import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Risk Predictor")
st.write("Enter the required information for an educational ML prediction.")

# Input form
with st.form("predict"):

    st.subheader("Medical Information")

    cholesterol = st.number_input(
        "Cholesterol",
        min_value=0.0,
        value=220.0
    )

    resting_bp = st.number_input(
        "Resting Blood Pressure",
        min_value=0.0,
        value=130.0
    )

    resting_ecg = st.selectbox(
        "Resting ECG",
        ["Normal", "ST", "LVH"]
    )

    submitted = st.form_submit_button("Predict")

# Prediction
if submitted:

    st.session_state.pop("prediction", None)

    try:
        with st.spinner("Processing prediction..."):

            response = requests.post(
                API + "/predict",
                json={
                    "Cholesterol": cholesterol,
                    "RestingBP": resting_bp,
                    "RestingECG": resting_ecg
                },
                timeout=15
            )

            response.raise_for_status()

            st.session_state["prediction"] = response.json()

    except requests.RequestException:
        st.error(
            "Prediction unavailable. Check your inputs "
            "and FastAPI connection."
        )

# Display result
if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    st.subheader("Prediction Result")

    probability = result["heart_disease_probability"]

    st.metric(
        "Model-estimated probability",
        f"{probability:.1%}"
    )

    st.write(
        "Model classification:",
        result["prediction"]
    )

    st.progress(probability)

    st.info(
        "This is an educational machine learning prediction "
        "and is not a medical diagnosis."
    )
