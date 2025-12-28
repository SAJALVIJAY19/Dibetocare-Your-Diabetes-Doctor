# utils/prediction.py
import joblib
import pandas as pd
import os

# ------------------ Paths ------------------ #
MODEL_PATH = "models/best_random_forest.pkl"
SCALER_PATH = "models/scaler.pkl"

# Now includes Gender column
FEATURE_NAMES = [
    'Gender', 'Pregnancies', 'Glucose', 'BloodPressure',
    'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
]

def load_model():
    """Load the trained model from disk."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

def load_scaler():
    """Load the scaler from disk."""
    if os.path.exists(SCALER_PATH):
        return joblib.load(SCALER_PATH)
    raise FileNotFoundError(f"Scaler not found at {SCALER_PATH}")

def predict_input(model, scaler, input_df: pd.DataFrame):
    """
    Runs prediction on a dataframe with patient features.
    Returns both prediction label and probability.

    input_df must contain columns: FEATURE_NAMES
    """
    if not isinstance(input_df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    # Validate required columns
    missing_cols = set(FEATURE_NAMES) - set(input_df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in input: {missing_cols}")

    # Reorder to match training
    input_df = input_df[FEATURE_NAMES]

    # Scale features
    X_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(X_scaled)
    probability = model.predict_proba(X_scaled)[:, 1]

    return prediction, probability
