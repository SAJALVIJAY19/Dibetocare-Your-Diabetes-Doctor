import speech_recognition as sr
import re
import pandas as pd

def transcribe_audio(file):
    """
    Converts speech audio file to text using Google's speech recognition.
    """
    recognizer = sr.Recognizer()
    with sr.AudioFile(file) as source:
        audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data)
    return text

def extract_features_from_text(text):
    """
    Extracts numeric and categorical features from the spoken text.
    Example: 'Glucose is 150, BMI 32, Age 45, Pregnancies 2, Gender male'
    """

    features = {
        'Gender': 1,
        'Pregnancies': 0,
        'Glucose': 120,
        'BloodPressure': 70,
        'SkinThickness': 20,
        'Insulin': 79,
        'BMI': 25,
        'DiabetesPedigreeFunction': 0.5,
        'Age': 33
    }

    num_pattern = r'(\b\w+\b)\s*(?:is|=)?\s*(\d+\.?\d*)'
    for match in re.findall(num_pattern, text.lower()):
        key, value = match
        for col in features:
            if col.lower() in key:
                features[col] = float(value)

    if "male" in text.lower():
        features['Gender'] = 0
    elif "female" in text.lower():
        features['Gender'] = 1

    if features['Gender'] == 0:
        features['Pregnancies'] = 0

    df = pd.DataFrame([features])
    return df
