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
    binary_cols = ['debt', 'fee_approval', 'international_student', 'high_school_drift', 'grade_adaptation']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0, 'Excellent': 1, 'Good': 2, 'Average': 3, 'Below Average': 4, 'Poor': 0})
    
    for col, le in encoders.items():
        if col in binary_cols:
            continue  # Skip binary columns already encoded
        if col in df.columns:
            df[col] = df[col].apply(lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else -1)
    
    X = df[features].values
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    confidence = float(np.max(model.predict_proba(X_scaled)) if hasattr(model, 'predict_proba') else 0.85)
    
    return {
        'predicted_grade': float(prediction),
        'confidence': confidence,
        'risk_level': 'High' if prediction < 2.0 else 'Medium' if prediction < 3.0 else 'Low'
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
        'region': 'North',
        'age': 20,
        'marital_status': 'Single',
        'department': 'Computer Science',
        'family_size': 4,
        'grade_adaptation': 'Good',
        'debt': 'No',
        'fee_approval': 'Yes',
        'age_selected': 20,
        'time_of_course': 'Morning',
        'international_student': 'No',
        'high_school_type': 'Public',
        'high_school_drift': 'No',
        'gpa_high_school': 3.5,
        'gpa_sem1': 3.2,
        'gpa_sem2': 3.4
    }
    
    result = predict_performance(student, model_data)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
