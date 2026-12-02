import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("Student_result.pkl")

st.title("Result Prediction")
st.write("Enter the student's academic details to predict the final result.")

study_hours = st.number_input(
    "Self Study Daily",
    min_value=0.0,
    max_value=11.0,
    value=5.0git add app.py
git commit -m "Fix number input types"
git push origin main
)

tuition_monthly = st.number_input(
    "Tuition Monthly",
    min_value=0.0,
    max_value=40.0,
    value=25.0
)

if st.button("Predict"):

    input_data = pd.DataFrame([{
        "Self_Study_Daily": study_hours,
        "Tution_Monthly": tuition_monthly
    }])

    pred = model.predict(input_data)

    if pred[0] == 1:
        st.success("Predicted Student Result: PASS")
    else:
        st.error("Predicted Student Result: FAIL")
