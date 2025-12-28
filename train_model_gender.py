import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime
from utils.prediction import load_model, load_scaler, predict_input
from utils.eda import show_eda
from utils.speech_to_text import transcribe_audio, extract_features_from_text
from utils.pdf_generator import generate_pdf_report

# ---------------- CONFIGURATION ----------------
st.set_page_config(page_title="DiabetoCare", layout="wide")
DATA_PATH = "diabetes.csv"

# ---------------- HOME PAGE ----------------
def home_page(df):
    st.title("🩺 DiabetoCare: Diabetes Prediction System")
    st.markdown("""
    **DiabetoCare** is an intelligent Streamlit application for early diabetes detection.
    It provides:
    - Manual and batch prediction
    - Interactive EDA (Exploratory Data Analysis)
    - Voice input (Speech-to-Text)
    - Auto-generated PDF report
    """)

    st.divider()
    st.subheader("📊 Dataset Overview")
    if df is not None:
        st.dataframe(df.head())
        st.info(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    else:
        st.warning("Dataset not found. Please ensure 'diabetes.csv' exists.")

# ---------------- PREDICTION PAGE ----------------
def prediction_page(model, scaler):
    st.header("🔍 Diabetes Prediction")

    feature_names = [
        'Gender', 'Pregnancies', 'Glucose', 'BloodPressure',
        'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ]

    tab1, tab2 = st.tabs(["🧍 Manual Input", "📂 CSV Upload"])

    with tab1:
        with st.form("manual_form"):
            c1, c2, c3, c4 = st.columns(4)
            gender = c1.selectbox("Gender", ["Male", "Female"])
            preg = c1.number_input("Pregnancies", min_value=0, max_value=20, value=0)
            glucose = c2.number_input("Glucose", 0, 300, 120)
            bp = c2.number_input("Blood Pressure", 0, 200, 70)
            skin = c3.number_input("Skin Thickness", 0, 100, 20)
            insulin = c3.number_input("Insulin", 0, 900, 79)
            bmi = c4.number_input("BMI", 0.0, 70.0, 25.0)
            dpf = c4.number_input("Diabetes Pedigree Function", 0.0, 5.0, 0.5)
            age = st.number_input("Age", 0, 120, 33)

            submit = st.form_submit_button("Predict")

        if submit:
            gender_val = 1 if gender == "Female" else 0
            if gender_val == 0:
                preg = 0  # For males

            input_df = pd.DataFrame([[gender_val, preg, glucose, bp, skin, insulin, bmi, dpf, age]], columns=feature_names)

            try:
                pred, prob = predict_input(model, scaler, input_df)
                label = "Diabetic" if pred[0] == 1 else "Non-Diabetic"
                color = "#E74C3C" if pred[0] == 1 else "#27AE60"
                st.markdown(f"### Prediction: <span style='color:{color}'>{label}</span>", unsafe_allow_html=True)
                st.write(f"**Probability:** {prob[0]:.3f}")

                st.session_state['last_input'] = input_df
                st.session_state['last_pred'] = label
                st.session_state['last_prob'] = float(prob[0])

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    with tab2:
        uploaded = st.file_uploader("Upload a CSV File", type=['csv'])
        if uploaded is not None:
            df_csv = pd.read_csv(uploaded)
            if not set(feature_names).issubset(df_csv.columns):
                st.error("Uploaded file missing required columns.")
            else:
                st.success("CSV Uploaded Successfully!")
                if st.button("Run Batch Prediction"):
                    preds, probs = predict_input(model, scaler, df_csv[feature_names])
                    df_csv['Prediction'] = preds
                    df_csv['Probability'] = probs
                    st.dataframe(df_csv.head())
                    csv = df_csv.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇ Download Results CSV", data=csv, file_name='batch_predictions.csv')

# ---------------- EDA PAGE ----------------
def eda_page(df):
    st.header("📈 Exploratory Data Analysis")
    if df is None:
        st.warning("Dataset not found. Please ensure 'diabetes.csv' exists.")
        return
    show_eda(df)

# ---------------- SPEECH PAGE ----------------
def speech_page(model, scaler):
    st.header("🎙️ Speech-to-Text Prediction")
    st.write("Upload an audio file (e.g., 'My glucose is 150, BMI is 25, age 40').")

    file = st.file_uploader("Upload Audio File", type=['wav', 'mp3'])
    if file:
       
