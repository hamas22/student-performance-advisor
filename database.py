from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'processed_features.csv'


def load_student_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError('Run python train.py first.')
    return pd.read_csv(DATA_PATH)


def select_student(student_id, module=None, presentation=None):
    data = load_student_data()
    student = data[data.id_student.eq(int(student_id))]
    if module:
        student = student[student.code_module.eq(module)]
    if presentation:
        student = student[student.code_presentation.eq(presentation)]
    if student.empty:
        raise ValueError('Student/course not found or not eligible at cutoff.')
    return student


def get_student_history(student_id, module=None, presentation=None):
    student = select_student(student_id, module, presentation)
    columns = ['code_module', 'code_presentation', 'cutoff_day',
               'assessment_count', 'average_score', 'vle_clicks', 'active_days']
    # JSON null rather than NaN.
    rows = student[columns].astype(object)
    return rows.where(pd.notna(rows), None).to_dict(orient='records')


def get_student_average(student_id, module=None, presentation=None):
    student = select_student(student_id, module, presentation)
    scores = student.average_score.dropna()
    return {'student_id': int(student_id),
            'average_score': None if scores.empty else round(float(scores.mean()), 2),
            'note': 'Mean of available course-level averages; null means unavailable.'}


def get_student_activity(student_id, module=None, presentation=None):
    student = select_student(student_id, module, presentation)
    return {'student_id': int(student_id), 'total_clicks': int(student.vle_clicks.sum()),
            'active_days': int(student.active_days.sum()),
            'note': 'Totals across selected enrollments; active days can overlap.'}


def get_at_risk_students(limit=20):
    from predict import load_artifacts
    _, model, info, data = load_artifacts()
    X = data[info['features']]
    mask = np.asarray(model.predict(X)).ravel() == 'At Risk'
    result = data.loc[mask, ['id_student', 'code_module', 'code_presentation']].copy()
    risk_index = list(model.classes_).index('At Risk')
    result['risk_probability'] = model.predict_proba(X)[mask, risk_index]
    return result.sort_values('risk_probability', ascending=False).head(limit).to_dict(orient='records')
