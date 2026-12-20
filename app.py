import os
import joblib
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE, "Logistic_Regression_heart.pkl"))
    scaler = joblib.load(os.path.join(BASE, "scaler.pkl"))
    columns = joblib.load(os.path.join(BASE, "columns.pkl"))
    return model, scaler, columns


model, scaler, expected_columns = load_artifacts()

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")
st.title("Heart Disease Prediction App")
st.caption("By Vishwas Sharma · Logistic Regression model · for learning purposes only")
st.markdown("Provide the following details:")

# The model was trained on the codes M/F and Y/N, so the dropdowns show
# friendly labels but we send the same codes the model saw in training.
SEX = {"Male": "M", "Female": "F"}
ANGINA = {"Yes": "Y", "No": "N"}

age = st.slider("Age", 18, 100, 40)
sex = SEX[st.selectbox("Sex", list(SEX))]
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = yes, 0 = no)", [0, 1])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.slider("Max Heart Rate", 60, 220, 150)
exercise_angina = ANGINA[st.selectbox("Exercise-Induced Angina", list(ANGINA))]
oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0, step=0.1)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        # The notebook converted the data with .astype(int), so the model was
        # trained on whole-number Oldpeak values. Match that here.
        "Oldpeak": int(oldpeak),
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1,
    }

    input_df = pd.DataFrame([raw_input])
    # Reference categories (F, ASY, LVH, N, Down) have no column: all zeros.
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1]

    if prediction == 1:
        st.error(f"High risk of heart disease (model probability: {probability:.0%})")
    else:
        st.success(f"Low risk of heart disease (model probability: {probability:.0%})")

st.info("This app is a machine learning demo, not medical advice. "
        "Please consult a doctor for any health concern.")
