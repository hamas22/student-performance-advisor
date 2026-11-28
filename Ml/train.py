#!/usr/bin/env python3
"""Model Training Module for Student Performance Advisor."""
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = 'data'
MODEL_PATH = 'model.pkl'
TARGET = 'target'


def load_data():
    """Load and merge data from 7 CSV files."""
    # Load all 7 CSV files
    student_info = pd.read_csv(os.path.join(DATA_DIR, 'studentInfo.csv'))
    student_assessment = pd.read_csv(os.path.join(DATA_DIR, 'studentAssessment.csv'))
    assessments = pd.read_csv(os.path.join(DATA_DIR, 'assessments.csv'))
    courses = pd.read_csv(os.path.join(DATA_DIR, 'courses.csv'))
    student_registration = pd.read_csv(os.path.join(DATA_DIR, 'studentRegistration.csv'))
    vle = pd.read_csv(os.path.join(DATA_DIR, 'vle.csv'))
    student_vle = pd.read_csv(os.path.join(DATA_DIR, 'studentVle.csv'))

    print(f"  studentInfo.csv: {len(student_info)} rows, {len(student_info.columns)} columns")
    print(f"  studentAssessment.csv: {len(student_assessment)} rows, {len(student_assessment.columns)} columns")
    print(f"  assessments.csv: {len(assessments)} rows, {len(assessments.columns)} columns")
    print(f"  courses.csv: {len(courses)} rows, {len(courses.columns)} columns")
    print(f"  studentRegistration.csv: {len(student_registration)} rows, {len(student_registration.columns)} columns")
    print(f"  vle.csv: {len(vle)} rows, {len(vle.columns)} columns")
    print(f"  studentVle.csv: {len(student_vle)} rows, {len(student_vle.columns)} columns")

    # Calculate final grade from student assessments
    final_grades = student_assessment.groupby('id_student')['score'].mean().reset_index()
    final_grades.columns = ['id_student', 'final_grade']
    
    # Create target (pass/fail based on score > 0)
    # A score of 0 typically means fail or withdrawn
    final_grades['target'] = (final_grades['final_grade'] > 0).astype(int)
    
    # Merge with student info
    df = student_info.merge(final_grades, on='id_student', how='inner')

    print(f"\n  Merged dataset: {len(df)} records, {len(df.columns)} columns")
    print(f"  Columns: {list(df.columns)}")

    return df


def preprocess_data(df):
    df = df.copy()

    categorical_cols = ['gender', 'region', 'highest_education', 'imd_band',
                        'age_band', 'disability', 'code_module', 'code_presentation']

    encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    exclude_cols = ['id_student', 'final_result', 'target', 'final_grade']
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols].values
    y = df[TARGET].values if TARGET in df.columns else df['target'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, encoders, scaler, feature_cols


def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n========== MODEL EVALUATION ==========")
    print(f"Accuracy: {acc:.4f}")
    print(f"Classification Report:")
    print(classification_report(y_test, y_pred))

    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"Cross-validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"======================================\n")

    return model


def main():
    print("=" * 50)
    print("Student Performance Model Training")
    print("=" * 50)

    print("\n1. Loading data from 7 CSV files...")
    df = load_data()
    print(f"   Total records: {len(df)}")

    print("\n2. Preprocessing data...")
    X, y, encoders, scaler, features = preprocess_data(df)
    print(f"   Features: {len(features)}")
    print(f"   Target: {TARGET} (binary classification)")

    print("\n3. Training model...")
    model = train_model(X, y)

    print("\n4. Saving model...")
    model_data = {
        'model': model,
        'features': features,
        'scaler': scaler,
        'encoders': encoders,
        'target': TARGET
    }

    # Save from Ml directory
    output_path = os.path.join('Ml', 'model.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(model_data, f)

    print(f"\nModel saved to {output_path}")
    print("=" * 50)


if __name__ == '__main__':
    main()
