"""Regression tool: predict a numeric academic score from 0 to 100."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "regression_model.pkl"
INFO_PATH = BASE / "models" / "regression_info.json"
DATA_PATH = BASE / "data" / "processed_features.csv"

# Form and agent inputs that correspond to trained columns.
MANUAL_FEATURES = {
    "submitted_assignments": "assessment_count",
    "missed_assignments": "missed_assessments",
    "platform_activity": "vle_clicks",
    "previous_attempts": "num_of_prev_attempts",
}


def load_model():
    if not MODEL_PATH.exists() or not INFO_PATH.exists():
        raise FileNotFoundError(
            "Regression model is missing. Run python train_regression.py first."
        )
    bundle = joblib.load(MODEL_PATH)
    info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    if bundle.get("features") != info.get("features"):
        raise ValueError("Regression model and regression_info.json do not match.")
    return bundle["model"], info


def _student_row(student_id, module=None, presentation=None):
    if not DATA_PATH.exists():
        raise FileNotFoundError("Processed student data is missing.")
    # Accept numeric strings only; anything else is treated as "no id provided"
    try:
        numeric_id = int(str(student_id).strip())
    except (TypeError, ValueError):
        raise ValueError(f"Student ID must be a number, got: {student_id!r}")
    data = pd.read_csv(DATA_PATH)
    selected = data[data.id_student.eq(numeric_id)]
    if module:
        selected = selected[selected.code_module.eq(module)]
    if presentation:
        selected = selected[selected.code_presentation.eq(presentation)]
    if selected.empty:
        raise ValueError("Student/course not found or not eligible at the cutoff.")
    if len(selected) > 1:
        options = ", ".join(selected.code_module + "/" + selected.code_presentation)
        raise ValueError(
            "Multiple enrollments; specify module and presentation: " + options
        )
    return selected.iloc[0]


def predict_performance(
    student_id=None,
    module=None,
    presentation=None,
    submitted_assignments=None,
    missed_assignments=None,
    platform_activity=None,
    previous_attempts=None,
):
    """Return a regression estimate. Raises FileNotFoundError or ValueError for bad lookups."""
    # Sanitize student_id: accept only digit strings or None
    if student_id is not None:
        s = str(student_id).strip()
        import re as _re
        if not _re.fullmatch(r"\d+", s):
            student_id = None
        else:
            student_id = s
    model, info = load_model()
    features = info["features"]
    manual = {
        "submitted_assignments": submitted_assignments,
        "missed_assignments": missed_assignments,
        "platform_activity": platform_activity,
        "previous_attempts": previous_attempts,
    }
    provided = {}
    source = "manual_features"

    if student_id not in (None, ""):
        row = _student_row(student_id, module or None, presentation or None)
        values = {feature: row.get(feature) for feature in features}
        source = "student_record"
        provided = {
            feature: None if pd.isna(value) else round(float(value), 4)
            for feature, value in values.items()
        }
    else:
        supplied = {
            name: value for name, value in manual.items() if value is not None
        }
        if not supplied:
            return {
                "error": (
                    "Missing inputs. Provide a student_id, or submitted_assignments, "
                    "missed_assignments, platform_activity, and previous_attempts."
                ),
                "missing": list(MANUAL_FEATURES),
            }
        values = {feature: None for feature in features}
        for name, feature in MANUAL_FEATURES.items():
            if manual[name] is not None:
                values[feature] = manual[name]
                if name == "submitted_assignments":
                    values["submitted_due"] = manual[name]
        provided = {
            name: value for name, value in manual.items() if value is not None
        }

    frame = pd.DataFrame([{
        feature: (np.nan if values.get(feature) is None else float(values.get(feature)))
        for feature in features
    }], columns=features)
    imputed = [
        feature for feature in features
        if frame.iloc[0][feature] is pd.NA or pd.isna(frame.iloc[0][feature])
    ]
    score = float(model.predict(frame)[0])
    score = max(0.0, min(100.0, score))
    return {
        "predicted_score": round(score, 2),
        "scale": "0-100",
        "target": info.get("target", "average_score"),
        "model_name": info.get("model_name"),
        "source": source,
        "features_provided": provided,
        "features_imputed": imputed,
        "test_mae": info.get("mae"),
        "note": info.get("note"),
    }
