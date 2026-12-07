"""Local student profiles and a separately trained, form-compatible ML service."""
import hashlib
import json
import math
import sqlite3
import uuid
from pathlib import Path
from contextlib import closing

import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent
DB = BASE / 'data' / 'student_advisor.db'
DATA = BASE / 'data' / 'processed_features.csv'
INFO = BASE / 'models' / 'model_info.json'
FORM_MODEL = BASE / 'models' / 'profile_models.pkl'
FEATURES = ['average_score', 'assessment_count',
            'missed_assessments', 'vle_clicks', 'num_of_prev_attempts']


def model_context():
    raw = INFO.read_bytes()
    info = json.loads(raw)
    return int(info['cutoff_day']), hashlib.sha256(raw).hexdigest()


def validate_profile(body):
    errors, profile = {}, {}
    profile['full_name'] = str(body.get('full_name') or '').strip()
    if len(profile['full_name']) > 100:
        errors['full_name'] = 'Use no more than 100 characters.'
    profile['course'] = str(body.get('course') or '').strip()
    if len(profile['course']) > 100:
        errors['course'] = 'Use no more than 100 characters for the subject name.'
    fields = {
        'average_score': (False, 100, True),
        'attendance_percentage': (False, 100, False),
        'study_hours_per_week': (False, 168, False),
        'submitted_assignments': (True, 1000, True),
        'missed_assignments': (True, 1000, True),
        'platform_activity': (True, 10000000, True),
        'previous_attempts': (True, 100, True),
    }
    for key, (integer, maximum, required) in fields.items():
        value = body.get(key)
        if value is None or value == '':
            if required:
                errors[key] = 'Please complete this field.'
            profile[key] = None
            continue
        try:
            if isinstance(value, bool):
                raise ValueError()
            number = float(value)
            if not math.isfinite(number) or not 0 <= number <= maximum or (integer and not number.is_integer()):
                raise ValueError()
            profile[key] = int(number) if integer else number
        except (TypeError, ValueError, OverflowError):
            errors[key] = f'Enter a {"whole number" if integer else "number"} between 0 and {maximum}.'
    if not errors and profile['submitted_assignments'] == 0:
        errors['submitted_assignments'] = 'At least one graded submission is needed for a score-based estimate.'
    cutoff, fingerprint = model_context()
    if str(body.get('cutoff_day')) != str(cutoff):
        errors['course'] = 'The model has changed. Reopen the form and use the current cutoff.'
    profile.update(cutoff_day=cutoff, model_fingerprint=fingerprint)
    return profile, errors


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute('''CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY, student_id TEXT NOT NULL UNIQUE,
        full_name TEXT, course TEXT NOT NULL, average_score REAL NOT NULL,
        attendance_percentage REAL, study_hours_per_week REAL,
        submitted_assignments INTEGER NOT NULL, missed_assignments INTEGER NOT NULL,
        platform_activity INTEGER NOT NULL, previous_attempts INTEGER NOT NULL,
        cutoff_day INTEGER NOT NULL, model_fingerprint TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')
    columns = {row[1] for row in con.execute('PRAGMA table_info(students)')}
    if 'user_id' not in columns:
        con.execute('ALTER TABLE students ADD COLUMN user_id TEXT')
    con.execute(
        'CREATE UNIQUE INDEX IF NOT EXISTS students_user_id ON students(user_id) WHERE user_id IS NOT NULL'
    )
    con.commit()
    return con


_PROFILE_KEYS = [
    'full_name', 'course', 'average_score', 'attendance_percentage',
    'study_hours_per_week', 'submitted_assignments', 'missed_assignments',
    'platform_activity', 'previous_attempts', 'cutoff_day', 'model_fingerprint',
]


def save_profile(profile, user_id):
    """Save academic data for the logged-in account. The same account keeps one profile."""
    user_id = str(user_id or '').strip()
    if not user_id:
        raise ValueError('user_id is required')
    with closing(connect()) as con, con:
        existing = con.execute(
            'SELECT student_id FROM students WHERE user_id=?', (user_id,)
        ).fetchone()
        values = [profile[key] for key in _PROFILE_KEYS]
        if existing:
            assignments = ','.join(f'{key}=?' for key in _PROFILE_KEYS)
            con.execute(
                f'UPDATE students SET {assignments}, updated_at=CURRENT_TIMESTAMP WHERE user_id=?',
                values + [user_id],
            )
            return existing['student_id']
        student_id = 'SPA-' + uuid.uuid4().hex
        columns = ['student_id', 'user_id', *_PROFILE_KEYS]
        con.execute(
            'INSERT INTO students (' + ','.join(columns) + ') VALUES (' +
            ','.join('?' for _ in columns) + ')',
            [student_id, user_id, *values],
        )
    return student_id


def load_profile(student_id):
    with closing(connect()) as con:
        row = con.execute('SELECT * FROM students WHERE student_id=?', (student_id,)).fetchone()
    return dict(row) if row else None


def load_profile_for_user(user_id):
    if not user_id:
        return None
    with closing(connect()) as con:
        row = con.execute('SELECT * FROM students WHERE user_id=?', (str(user_id),)).fetchone()
    return dict(row) if row else None


def profile_features(p):
    return pd.DataFrame([{
        'average_score': p['average_score'],
        'assessment_count': p['submitted_assignments'], 'missed_assessments': p['missed_assignments'],
        'vle_clicks': p['platform_activity'], 'num_of_prev_attempts': p['previous_attempts'],
    }], columns=FEATURES)


def predict_profile(p):
    from regression import predict_performance

    cutoff, fingerprint = model_context()
    if p['cutoff_day'] != cutoff or p['model_fingerprint'] != fingerprint:
        raise ValueError('Your profile uses an earlier model. Create a new profile for the current cutoff.')
    result = predict_performance(
        submitted_assignments=p['submitted_assignments'],
        missed_assignments=p['missed_assignments'],
        platform_activity=p['platform_activity'],
        previous_attempts=p['previous_attempts'],
    )
    if result.get('error'):
        raise RuntimeError(result['error'])
    result['cutoff_day'] = cutoff
    result['self_reported_average_score'] = p['average_score']
    result['note'] = (
        'Regression estimate from the activity fields. The self-reported average '
        'is not the prediction. This is not a guaranteed result.'
    )
    return result


def recommendations(p):
    items = []
    if p['average_score'] < 60:
        items.append('Review low-scoring assessments with your tutor and practise similar questions.')
    if p['missed_assignments']:
        items.append('Check missed assignments and deadlines with your tutor.')
    if p['platform_activity'] == 0:
        items.append('Start using the online course materials regularly.')
    if p.get('attendance_percentage') is not None and p['attendance_percentage'] < 75:
        items.append('Discuss attendance barriers and a feasible attendance plan with your tutor.')
    if p.get('study_hours_per_week') is not None and p['study_hours_per_week'] < 5:
        items.append('Try a manageable weekly study schedule, adjusted to your course workload.')
    return items or ['Maintain a consistent study schedule and review feedback from your assessments.']
