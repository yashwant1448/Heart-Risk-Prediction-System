import streamlit as st
import pandas as pd
import pickle

# ==============================
# Load Trained Model
# ==============================

model = pickle.load(open('heart_model.pkl', 'rb'))

# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ==============================
# App Title
# ==============================

st.title("❤️ Heart Disease Prediction App")

st.write(
    "Enter patient details below to predict the possibility of heart disease."
)

st.write("---")

# ==============================
# User Inputs
# ==============================

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30
)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

cp = st.selectbox(
    "Chest Pain Type (cp)",
    [0, 1, 2, 3]
)

trestbps = st.number_input(
    "Resting Blood Pressure (trestbps)",
    min_value=50,
    max_value=250,
    value=120
)

chol = st.number_input(
    "Cholesterol (chol)",
    min_value=50,
    max_value=700,
    value=200
)

fbs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl (fbs)",
    [0, 1]
)

restecg = st.selectbox(
    "Resting ECG Results (restecg)",
    [0, 1, 2]
)

thalach = st.number_input(
    "Maximum Heart Rate Achieved (thalach)",
    min_value=50,
    max_value=250,
    value=150
)

exang = st.selectbox(
    "Exercise Induced Angina (exang)",
    [0, 1]
)

oldpeak = st.number_input(
    "Oldpeak",
    min_value=0.0,
    max_value=10.0,
    value=1.0
)

slope = st.selectbox(
    "Slope",
    [0, 1, 2]
)

ca = st.selectbox(
    "Number of Major Vessels (ca)",
    [0, 1, 2, 3, 4]
)

thal = st.selectbox(
    "Thal",
    [0, 1, 2, 3]
)

# ==============================
# Encode Inputs
# ==============================

sex = 1 if sex == "Male" else 0

# ==============================
# Prediction Button
# ==============================

if st.button("Predict Heart Disease"):

    # Create Input DataFrame
    input_data = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'cp': cp,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': fbs,
        'restecg': restecg,
        'thalach': thalach,
        'exang': exang,
        'oldpeak': oldpeak,
        'slope': slope,
        'ca': ca,
        'thal': thal
    }])

    # Prediction
    prediction = model.predict(input_data)

    # Prediction Probability (Optional)
    try:
        probability = model.predict_proba(input_data)
        confidence = probability[0][1] * 100
    except:
        confidence = None

    # Result
    st.write("---")

    if prediction[0] == 1:
        st.error("⚠️ High Chance of Heart Disease Detected")
    else:
        st.success("✅ No Heart Disease Detected")

    # Confidence Score
    if confidence is not None:
        st.info(f"Prediction Confidence: {confidence:.2f}%")

# ==============================
# Footer
# ==============================

st.write("---")
st.caption("Machine Learning based Heart Disease Prediction System")
