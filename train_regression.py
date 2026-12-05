"""Train the Project 5 regression model.

Predicts a numeric academic score from 0 to 100 (average non-exam assessment
score). Score columns are not used as inputs. Does not overwrite the older
classification artifacts.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "processed_features.csv"
MODEL_PATH = BASE / "models" / "regression_model.pkl"
INFO_PATH = BASE / "models" / "regression_info.json"

FEATURES = [
    "num_of_prev_attempts",
    "studied_credits",
    "assessment_count",
    "submitted_due",
    "late_submissions",
    "missed_assessments",
    "submission_rate",
    "vle_clicks",
    "active_days",
    "activity_rate",
    "days_since_last_activity",
]
TARGET = "average_score"


def train():
    data = pd.read_csv(DATA)
    missing = [column for column in FEATURES + [TARGET] if column not in data.columns]
    if missing:
        raise ValueError("Processed data is missing columns: " + ", ".join(missing))
    data = data.dropna(subset=[TARGET])
    data = data[data[TARGET].between(0, 100)].reset_index(drop=True)
    if len(data) < 100:
        raise ValueError("Not enough scored rows to train the regression model.")

    features = data[FEATURES]
    target = data[TARGET]
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.08,
            random_state=42,
        )),
    ])
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    info = {
        "task": "regression",
        "target": TARGET,
        "scale": "0-100",
        "model_name": "HistGradientBoostingRegressor",
        "features": FEATURES,
        "rows": int(len(data)),
        "test_rows": int(len(test_y)),
        "mae": round(float(mean_absolute_error(test_y, predictions)), 4),
        "r2": round(float(r2_score(test_y, predictions)), 4),
        "note": "Estimate of average assessment score. Not a guaranteed final mark.",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(
        f"Saved {MODEL_PATH.name}: MAE={info['mae']}, R2={info['r2']}, rows={info['rows']}"
    )
    return info


if __name__ == "__main__":
    train()
