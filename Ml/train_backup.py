#!/usr/bin/env python3
"""Model Training Module for Student Performance Advisor."""
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def load_data():
    df = pd.read_csv('../data/dataset.csv')
    return df

def preprocess_data(df):
    df = df.copy()
    # Encode categorical columns
    categorical_cols = ['gender', 'region', 'department', 'marital_status', 
                        'grade_adaptation', 'debt', 'fee_approval', 
                        'time_of_course', 'international_student', 'high_school_type']
    encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    # Encode binary columns
    df['international_student'] = df['international_student'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
    df['debt'] = df['debt'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
    df['fee_approval'] = df['fee_approval'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
    df['high_school_drift'] = df['high_school_drift'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
    # Select features
    feature_cols = [c for c in df.columns if c not in ['id', 'student_id', 'code_student', 
                                                         'date_of_birth', 'first_department', 
                                                         'gpa_high_school', 'final_grade', 'semester_grade']]
    # Keep only numeric columns for features
    numeric_features = ['age', 'family_size', 'gpa_sem1', 'gpa_sem2']
    for col in ['gender', 'region', 'department', 'marital_status', 
                'grade_adaptation', 'debt', 'fee_approval', 
                'time_of_course', 'international_student', 'high_school_type', 'high_school_drift']:
        if col in df.columns and col not in numeric_features:
            numeric_features.append(col)
    feature_cols = [c for c in numeric_features if c in df.columns]
    X = df[feature_cols].astype(float).values
    y = df['gpa_sem2'].values  # Use gpa_sem2 as target
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, encoders, scaler, feature_cols

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    score = r2_score(y_test, model.predict(X_test))
    print(f"Model R2 Score: {score:.4f}")
    return model

def main():
    print("Training model...")
    df = load_data()
    X, y, encoders, scaler, features = preprocess_data(df)
    model = train_model(X, y)
    model_data = {'model': model, 'features': features, 'scaler': scaler, 'encoders': encoders}
    with open('model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    print("Model saved to model.pkl")

if __name__ == '__main__':
    main()
