
import os
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "KNN_heart.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
expected_columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))

st.title("Heart Disease Prediction")
st.write("Enter the details below to get a model prediction.")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain = st.selectbox(
    "Chest Pain Type", ["ATA", "NAP", "TA", "ASY"]
)
resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)", 80, 200, 120
)
cholesterol = st.number_input(
    "Cholesterol (mg/dl)", 100, 600, 200
)
resting_ecg = st.selectbox(
    "Resting ECG", ["Normal", "ST", "LVH"]
)
fasting_blood_sugar = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"]
)
max_heart_rate = st.number_input(
    "Max Heart Rate Achieved", 60, 220, 150
)
exercise_angina = st.selectbox(
    "Exercise Induced Angina", ["Y", "N"]
)
oldpeak = st.slider(
    "Oldpeak (ST depression)", 0.0, 6.0, 1.0
)
st_slope = st.selectbox(
    "ST Slope", ["Up", "Flat", "Down"]
)

if st.button("Predict"):
    try:
        # Numerical features
        raw_data = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": 1 if fasting_blood_sugar == "Yes" else 0,
            "MaxHR": max_heart_rate,
            "Oldpeak": oldpeak
        }

        # One-hot encoded categorical features
        categories = {
            "Sex": sex,
            "ChestPainType": chest_pain,
            "RestingECG": resting_ecg,
            "ExerciseAngina": exercise_angina,
            "ST_Slope": st_slope
        }

        for feature, selected_value in categories.items():
            for col in expected_columns:
                if col.startswith(feature + "_"):
                    raw_data[col] = int(
                        col == f"{feature}_{selected_value}"
                    )

        # Match the exact training columns and order
        input_data = pd.DataFrame([raw_data])
        input_data = input_data.reindex(
            columns=expected_columns, fill_value=0
        )

        # Scale input using the saved scaler
        scaled_input = scaler.transform(input_data)

        # Predict
        prediction = model.predict(scaled_input)

        if prediction[0] == 1:
            st.error("Model prediction: Heart disease detected.")
        else:
            st.success("Model prediction: Heart disease not detected.")

        st.caption(
            "This is a machine-learning prediction, not a medical diagnosis."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
