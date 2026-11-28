#!/usr/bin/env python3
"""Prediction Module for Student Performance Advisor."""
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.preprocessing import LabelEncoder

MODEL_PATH = 'model.pkl'


def load_model():
    """Load trained model and preprocessing objects."""
    with open(MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
    return data


def predict_performance(student_data, model_data=None):
    """
    Predict student performance based on input features.
    Args:
        student_data: dict with student features
        model_data: pre-loaded model data (optional)
    Returns:
        dict with prediction and confidence
    """
    if model_data is None:
        model_data = load_model()

    model = model_data['model']
    scaler = model_data['scaler']
    encoders = model_data['encoders']
    features = model_data['features']

    df = pd.DataFrame([student_data])

    # Encode binary columns first
    binary_cols = ['disability']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0, 'N': 0, 'Y': 1}).fillna(0).astype(int)

    # Encode categorical columns using saved encoders
    for col, le in encoders.items():
        if col in df.columns and col not in binary_cols:
            df[col] = df[col].apply(lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else -1)

    # Ensure all feature columns exist
    for col in features:
        if col not in df.columns:
            df[col] = 0

    # Select only the features used in training, in the correct order
    X = df[features].values
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0]
    confidence = float(max(probability))

    return {
        'predicted_pass': int(prediction),
        'predicted_label': 'Pass' if prediction == 1 else 'Fail/Withdrawn',
        'confidence': confidence,
        'risk_level': 'Low' if prediction == 1 else 'High'
    }


def batch_predict(df, model_data=None):
    """Predict for multiple students."""
    predictions = []

    for idx, row in df.iterrows():
        student_dict = row.to_dict()
        result = predict_performance(student_dict, model_data)
        predictions.append(result)

    return predictions


def main():
    """Example usage."""
    model_data = load_model()

    student = {
        'gender': 'M',
        'region': 'East Anglian Region',
        'highest_education': 'HE Qualification',
        'imd_band': '90-100%',
        'age_band': '35-55',
        'num_of_prev_attempts': 0,
        'studied_credits': 240,
        'disability': 'N',
        'code_module': 'AAA',
        'code_presentation': '2013J',
        'date_registration': -159,
        'date_unregistration': 0
    }

    result = predict_performance(student, model_data)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
