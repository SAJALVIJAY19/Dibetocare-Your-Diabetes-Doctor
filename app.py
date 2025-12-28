import streamlit as st
import pandas as pd
import os
from datetime import datetime

from utils.prediction import load_model, load_scaler, predict_input
from utils.eda import show_eda
from utils.speech_to_text import transcribe_audio, extract_features_from_text
from utils.pdf_generator import generate_pdf_report

st.set_page_config(page_title="DiabetoCare", page_icon="🩺", layout="wide")

DATA_PATH = "diabetes.csv"

@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

def page_home(df):
    st.title("🩺 Diabetes Prediction System")
    st.markdown("""
    Welcome to **DiabetoCare**, a machine learning–based system for early diabetes detection.
    
    ### 🔹 Features:
    - Predict diabetes using health parameters  
    - Explore dataset patterns with interactive EDA  
    - Voice-based prediction via Speech-to-Text  
    - Download personalized PDF reports  
    """)
    st.divider()

    if df is not None:
        st.subheader("📊 Dataset Overview")
        st.dataframe(df.head())
        st.info(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
    else:
        st.warning("Dataset not found. Please ensure 'diabetes.csv' exists in the project folder.")


# -------------------- PREDICTION PAGE --------------------
def page_prediction(model, scaler):
    st.header("🔍 Diabetes Prediction")

    feature_names = [
        'Gender', 'Pregnancies', 'Glucose', 'BloodPressure',
        'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ]

    tab1, tab2 = st.tabs(["🧍 Manual Input", "📂 CSV Upload"])

    with tab1:
        with st.form("manual_input_form"):
            c1, c2, c3, c4 = st.columns(4)

            gender = c1.selectbox("Gender", ["Male", "Female"])
            preg = c1.number_input("Pregnancies", 0, 20, 0)
            glucose = c2.number_input("Glucose", 0, 300, 120)
            bp = c2.number_input("Blood Pressure", 0, 200, 70)
            skin = c3.number_input("Skin Thickness", 0, 100, 20)
            insulin = c3.number_input("Insulin", 0, 900, 79)
            bmi = c4.number_input("BMI", 0.0, 70.0, 25.0)
            dpf = c4.number_input("Diabetes Pedigree Function", 0.0, 5.0, 0.5)
            age = st.number_input("Age", 0, 120, 33)

            submitted = st.form_submit_button("Predict")

        if submitted:
            gender_val = 1 if gender == "Female" else 0
            if gender_val == 0:
                preg = 0  # Males cannot have pregnancies

            input_df = pd.DataFrame(
                [[gender_val, preg, glucose, bp, skin, insulin, bmi, dpf, age]],
                columns=feature_names
            )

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
        uploaded_file = st.file_uploader("Upload a CSV file", type=['csv'])
        if uploaded_file:
            df_csv = pd.read_csv(uploaded_file)
            if not set(feature_names).issubset(df_csv.columns):
                st.error("CSV file missing required columns.")
            else:
                if st.button("Run Batch Prediction"):
                    preds, probs = predict_input(model, scaler, df_csv[feature_names])
                    df_csv["Prediction"] = preds
                    df_csv["Probability"] = probs
                    st.dataframe(df_csv.head())
                    csv_data = df_csv.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇ Download Predictions CSV", csv_data, "predictions.csv", "text/csv")


# -------------------- EDA PAGE --------------------
def page_eda(df):
    st.header("📈 Exploratory Data Analysis")
    if df is None:
        st.warning("Dataset not found.")
        return
    show_eda(df)


# -------------------- SPEECH PAGE --------------------
def page_speech(model, scaler):
    st.header("🎙️ Speech-to-Text Prediction")
    st.write("Upload an audio file describing patient features (e.g., 'Glucose 150, BMI 28, Age 40').")

    audio = st.file_uploader("Upload Audio File", type=['wav', 'mp3', 'm4a'])
    if audio:
        st.audio(audio)
        if st.button("Transcribe and Predict"):
            try:
                text = transcribe_audio(audio)
                st.success(f"Transcribed Text: {text}")

                input_df = extract_features_from_text(text)
                st.write("Extracted Features:")
                st.dataframe(input_df)

                pred, prob = predict_input(model, scaler, input_df)
                label = "Diabetic" if pred[0] == 1 else "Non-Diabetic"
                color = "#E74C3C" if pred[0] == 1 else "#27AE60"
                st.markdown(f"### Prediction: <span style='color:{color}'>{label}</span>", unsafe_allow_html=True)
                st.write(f"**Probability:** {prob[0]:.3f}")
            except Exception as e:
                st.error(f"Error during speech prediction: {e}")


# -------------------- PDF REPORT PAGE --------------------
def page_pdf():
    st.header("📄 Generate PDF Report")

    if 'last_input' not in st.session_state:
        st.warning("No prediction available yet. Please make a prediction first.")
        return

    if st.button("Generate PDF Report"):
        try:
            input_df = st.session_state['last_input']
            pred = st.session_state['last_pred']
            prob = st.session_state['last_prob']

            out_path = generate_pdf_report(input_df, pred, prob)
            with open(out_path, "rb") as f:
                st.download_button("⬇ Download Report", f, file_name="diabetes_report.pdf")
        except Exception as e:
            st.error(f"Failed to generate report: {e}")


# -------------------- MAIN APP --------------------
def main():
    df = load_data()
    model = load_model()
    scaler = load_scaler()

    st.sidebar.title("🩺 Navigation")
    choice = st.sidebar.radio("Go to:", ["Home", "Prediction", "EDA", "Speech-to-Text", "PDF Report"])

    if choice == "Home":
        page_home(df)
    elif choice == "Prediction":
        page_prediction(model, scaler)
    elif choice == "EDA":
        page_eda(df)
    elif choice == "Speech-to-Text":
        page_speech(model, scaler)
    elif choice == "PDF Report":
        page_pdf()




if __name__ == "__main__":
    main()
