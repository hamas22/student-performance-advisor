import json
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'models' / 'trained_model.pkl'
RISK_PATH = BASE_DIR / 'models' / 'risk_model.pkl'
INFO_PATH = BASE_DIR / 'models' / 'model_info.json'
DATA_PATH = BASE_DIR / 'data' / 'processed_features.csv'


def load_model():
    return joblib.load(MODEL_PATH)


def load_artifacts():
    for path in [MODEL_PATH, RISK_PATH, INFO_PATH, DATA_PATH]:
        if not path.exists():
            raise FileNotFoundError('Run python train.py first: ' + path.name)
    info = json.loads(INFO_PATH.read_text(encoding='utf-8'))
    if 'risk_model' not in info:
        raise ValueError('Old model artifacts. Retrain using the updated train.py.')
    data = pd.read_csv(DATA_PATH)
    features = info['features']
    if (not set(features).issubset(data.columns) or 'cutoff_day' not in data
            or not data.cutoff_day.eq(info['cutoff_day']).all()):
        raise ValueError('Model and processed data do not match. Retrain.')
    return load_model(), joblib.load(RISK_PATH), info, data


def predict_student(student_id, code_module=None, code_presentation=None):
    """Graded prediction: a numeric score from 0 to 100, not a class label."""
    from regression import predict_performance

    result = predict_performance(
        student_id=student_id,
        module=code_module,
        presentation=code_presentation,
    )
    if isinstance(result, dict) and result.get("error"):
        raise ValueError(result["error"])
    return result


def predict_student_class(student_id, code_module=None, code_presentation=None):
    """Older four-class model. Not used by the LangGraph agent."""
    model, risk_model, info, data = load_artifacts()
    selected = data[data.id_student.eq(int(student_id))]
    if code_module:
        selected = selected[selected.code_module.eq(code_module)]
    if code_presentation:
        selected = selected[selected.code_presentation.eq(code_presentation)]
    if selected.empty:
        raise ValueError('Student/course not found or not eligible at the cutoff.')
    if len(selected) > 1:
        options = ', '.join(selected.code_module + '/' + selected.code_presentation)
        raise ValueError('Multiple enrollments; specify module and presentation: ' + options)
    X = selected[info['features']]
    row = selected.iloc[0]
    result = str(np.asarray(model.predict(X)).ravel()[0])
    probs = dict(zip(model.classes_, model.predict_proba(X)[0]))
    risk_result = str(np.asarray(risk_model.predict(X)).ravel()[0])
    risk_probs = dict(zip(risk_model.classes_, risk_model.predict_proba(X)[0]))
    return {
        'student_id': int(student_id),
        'module': str(row.code_module),
        'presentation': str(row.code_presentation),
        'predicted_result': result,
        'risk_level': 'High' if risk_result == 'At Risk' else 'Low',
        'risk_prediction': risk_result,
        'risk_probability': round(float(risk_probs['At Risk']), 4),
        'confidence': round(float(probs[result]), 4),
        'class_probabilities': {str(k): round(float(v), 4) for k, v in probs.items()},
        'model_name': info['model_name'],
        'risk_model_name': info['risk_model']['model_name'],
        'cutoff_day': int(info['cutoff_day']),
        'score_proxy_enabled': info['score_proxy_enabled'],
        'main_model_factors': [
            {'feature': name, 'importance': round(float(value), 4)}
            for name, value in sorted(info.get('feature_importance', {}).items(),
                key=lambda item: item[1], reverse=True)[:3] if value > 0
        ],
        'factor_note': 'Global permutation importance, not an individual or causal explanation.',
        'note': 'Model estimates, not guaranteed or calibrated probabilities.'
    }


if __name__ == '__main__':
    try:
        student = input('Student ID: ')
        module = input('Module (optional): ').strip() or None
        presentation = input('Presentation (optional): ').strip() or None
        print(json.dumps(predict_student(student, module, presentation), indent=2))
    except (ValueError, FileNotFoundError) as error:
        print('Prediction error:', error)
