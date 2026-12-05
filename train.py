"""Prepare OULAD features and train the graded regression model.

Running this file with no arguments predicts a numeric average assessment
score from 0 to 100 and saves models/regression_model.pkl. The older
classification fit is optional (--task classification) and is not the model
the LangGraph agent calls.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from model_utils import CatBoostAdapter, ProbabilityEnsemble
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent
RAW = BASE / 'data' / 'raw'
MODELS = BASE / 'models'
KEYS = ['id_student', 'code_module', 'code_presentation']
CAT = ['code_module', 'highest_education', 'presentation_term']
LABELS = ['Distinction', 'Fail', 'Pass', 'Withdrawn']
SCORES = ['average_score', 'score_std', 'weighted_average_score']
ACTIVITY_TYPES = ['forumng', 'quiz', 'oucontent', 'resource', 'subpage', 'homepage', 'url', 'other']
SEED = 42


def read(name):
    return pd.read_csv(RAW / (name + '.csv'))


def prepare_features(cutoff, use_scores):
    data = read('studentInfo')[KEYS + ['final_result', 'highest_education',
        'num_of_prev_attempts', 'studied_credits']]
    reg = read('studentRegistration')[KEYS + ['date_registration', 'date_unregistration']]
    data = data.merge(reg, on=KEYS, validate='one_to_one')
    data = data[data.final_result.isin(LABELS) &
        (data.date_registration.isna() | data.date_registration.le(cutoff)) &
        (data.date_unregistration.isna() | data.date_unregistration.gt(cutoff))].copy()
    data['registration_lead_days'] = -data.pop('date_registration')
    data['registered_before_cutoff'] = data.registration_lead_days.notna().astype(int)
    data = data.drop(columns='date_unregistration')
    data['presentation_term'] = data.code_presentation.str[-1]
    courses = read('courses')[KEYS[1:] + ['module_presentation_length']]
    data = data.merge(courses, on=KEYS[1:], how='left', validate='many_to_one')
    # Do not forecast after a course has already ended.
    data = data[data.module_presentation_length.gt(cutoff)].copy()
    data['course_progress'] = cutoff / data.module_presentation_length
    schedule = read('assessments')
    due = schedule[schedule.date.le(cutoff) & schedule.date.ge(0) & schedule.assessment_type.ne('Exam')]
    due_counts = due.groupby(KEYS[1:]).id_assessment.nunique().rename('due_count')
    data = data.merge(due_counts, on=KEYS[1:], how='left')
    a = read('studentAssessment').merge(schedule, on='id_assessment', validate='many_to_one')
    a = a[a.date_submitted.le(cutoff) & a.date_submitted.ge(0) & a.is_banked.ne(1) & a.assessment_type.ne('Exam')].copy()
    a['submitted_due'] = (a.date.le(cutoff) & a.date.ge(0)).astype(int)
    a['late'] = a.date.notna() & a.date_submitted.gt(a.date)
    a['score_weight'] = a.weight.where(a.score.notna() & a.weight.gt(0), 0)
    a['weighted'] = a.score.fillna(0) * a.score_weight
    ag = a.groupby(KEYS).agg(assessment_count=('id_assessment', 'nunique'),
        submitted_due=('submitted_due', 'sum'), late_submissions=('late', 'sum'),
        average_score=('score', 'mean'), score_std=('score', 'std'),
        weight_sum=('score_weight', 'sum'), weighted_sum=('weighted', 'sum')).reset_index()
    ag['weighted_average_score'] = ag.weighted_sum / ag.weight_sum.replace(0, np.nan)
    data = data.merge(ag.drop(columns=['weight_sum', 'weighted_sum']), on=KEYS, how='left')
    # Assessment schedule, submitted weight, and individual marks by due-date slot.
    # Never use a submission made after cutoff; do not include exam marks.
    due = due.sort_values(['code_module', 'code_presentation', 'date', 'id_assessment']).copy()
    due['slot'] = due.groupby(KEYS[1:]).cumcount() + 1
    due_summary = due.groupby(KEYS[1:]).agg(due_weight=('weight', 'sum'),
        most_recent_due=('date', 'max')).reset_index()
    data = data.merge(due_summary, on=KEYS[1:], how='left', validate='many_to_one')
    a_due = a.merge(due[['id_assessment', 'slot']], on='id_assessment', how='inner', validate='many_to_one')
    a_due['late_days'] = (a_due.date_submitted - a_due.date).clip(lower=0)
    a_due['submitted_weight'] = a_due.weight.fillna(0)
    due_student = a_due.groupby(KEYS).agg(submitted_weight=('submitted_weight', 'sum'),
        mean_late_days=('late_days', 'mean'), max_late_days=('late_days', 'max'),
        last_submission=('date_submitted', 'max')).reset_index()
    data = data.merge(due_student, on=KEYS, how='left', validate='one_to_one')
    data['due_weight'] = data.due_weight.fillna(0)
    data['submitted_weight'] = data.submitted_weight.fillna(0)
    data['missing_weight'] = (data.due_weight - data.submitted_weight).clip(lower=0)
    data['weight_completion'] = data.submitted_weight / data.due_weight.replace(0, np.nan)
    data['days_since_last_submission'] = (cutoff - data.pop('last_submission')).fillna(cutoff + 1)
    data['days_since_last_due'] = cutoff - data.pop('most_recent_due')
    a_due['submitted_flag'] = 1
    # A missing slot remains missing (the course may not have that slot).
    if len(a_due):
        slots = a_due.pivot_table(index=KEYS, columns='slot', values='submitted_flag', aggfunc='max')
        slots.columns = [f'assessment_slot_{int(c)}_submitted' for c in slots.columns]
        data = data.merge(slots.reset_index(), on=KEYS, how='left', validate='one_to_one')
        for col in slots.columns:
            data[col] = data[col].fillna(0)
    if use_scores:
        scored = a.sort_values(['date_submitted', 'id_assessment']).copy()
        scored = scored[scored.score.notna()]
        scored['score_under_40'] = scored.score.lt(40).astype(int)
        scored['score_over_85'] = scored.score.ge(85).astype(int)
        score_summary = scored.groupby(KEYS).agg(min_score=('score', 'min'), max_score=('score', 'max'),
            first_score=('score', 'first'), latest_score=('score', 'last'),
            low_score_count=('score_under_40', 'sum'), high_score_count=('score_over_85', 'sum')).reset_index()
        data = data.merge(score_summary, on=KEYS, how='left', validate='one_to_one')
        data['score_trend'] = data.latest_score - data.first_score
        earned = a_due.groupby(KEYS).agg(earned_weighted_points=('weighted', 'sum'),
            scored_due_weight=('score_weight', 'sum')).reset_index()
        data = data.merge(earned, on=KEYS, how='left', validate='one_to_one')
        data['earned_weighted_points'] = data.earned_weighted_points.fillna(0) / 100
        data['scored_due_weight'] = data.scored_due_weight.fillna(0)
        data['score_against_due_weight'] = 100 * data.earned_weighted_points / data.due_weight.replace(0, np.nan)
        if len(a_due):
            marks = a_due.pivot_table(index=KEYS, columns='slot', values='score', aggfunc='mean')
            marks.columns = [f'assessment_slot_{int(c)}_score' for c in marks.columns]
            data = data.merge(marks.reset_index(), on=KEYS, how='left', validate='one_to_one')
        for typ in ['TMA', 'CMA']:
            sub = scored[scored.assessment_type.eq(typ)]
            stats = sub.groupby(KEYS).score.agg(['mean', 'min', 'count'])
            stats.columns = [f'{typ.lower()}_score_{c}' for c in stats.columns]
            data = data.merge(stats.reset_index(), on=KEYS, how='left', validate='one_to_one')
    vle_meta = read('vle')[KEYS[1:] + ['id_site', 'activity_type']].drop_duplicates(KEYS[1:] + ['id_site'])
    parts, days, sites, activity_parts = [], [], [], []
    cols = ['vle_clicks', 'pre_course_clicks'] + [f'week_{w}_clicks' for w in range(4)]
    for chunk in pd.read_csv(RAW / 'studentVle.csv', chunksize=500_000,
            usecols=KEYS + ['date', 'id_site', 'sum_click']):
        c = chunk[chunk.date.le(cutoff) & chunk.sum_click.gt(0)].copy()
        if c.empty:
            continue
        c['pre_course_clicks'] = c.sum_click.where(c.date.lt(0), 0)
        c['vle_clicks'] = c.sum_click.where(c.date.ge(0), 0)
        for week in range(4):
            end = cutoff - 7 * week
            c[f'week_{week}_clicks'] = c.sum_click.where(c.date.between(max(0, end-6), end), 0)
        parts.append(c.groupby(KEYS)[cols].sum())
        c = c[c.date.ge(0)]
        if not c.empty:
            activity = c.merge(vle_meta, on=KEYS[1:] + ['id_site'], how='left', validate='many_to_one')
            activity['kind'] = activity.activity_type.where(activity.activity_type.isin(ACTIVITY_TYPES), 'other')
            by_type = activity.groupby(KEYS + ['kind']).sum_click.sum().unstack(fill_value=0)
            by_type = by_type.reindex(columns=ACTIVITY_TYPES, fill_value=0)
            by_type.columns = [f'activity_{t}_clicks' for t in by_type.columns]
            activity_parts.append(by_type)
        days.append(c[KEYS + ['date']].drop_duplicates())
        sites.append(c[KEYS + ['id_site']].drop_duplicates())
    if not parts:
        raise ValueError('No VLE activity before cutoff.')
    clicks = pd.concat(parts).groupby(level=KEYS).sum().reset_index()
    d = pd.concat(days).drop_duplicates().groupby(KEYS).date.agg(active_days='nunique', last_activity='max').reset_index()
    s = pd.concat(sites).drop_duplicates().groupby(KEYS).id_site.nunique().rename('unique_materials')
    data = data.merge(clicks, on=KEYS, how='left').merge(d, on=KEYS, how='left').merge(s, on=KEYS, how='left')
    if activity_parts:
        by_type = pd.concat(activity_parts).groupby(level=KEYS).sum().reset_index()
        data = data.merge(by_type, on=KEYS, how='left', validate='one_to_one')
        for typ in ACTIVITY_TYPES:
            col = f'activity_{typ}_clicks'
            data[col] = data[col].fillna(0)
            data[f'activity_{typ}_share'] = data[col] / data.vle_clicks.fillna(0).clip(lower=1)
    counts = cols + ['active_days', 'unique_materials', 'due_count', 'assessment_count', 'submitted_due', 'late_submissions']
    data[counts] = data[counts].fillna(0)
    data['missed_assessments'] = (data.due_count - data.submitted_due).clip(lower=0)
    data['submission_rate'] = data.submitted_due / data.due_count.replace(0, np.nan)
    data['days_since_last_activity'] = (cutoff - data.pop('last_activity')).fillna(cutoff + 1)
    data['activity_rate'] = data.active_days / (cutoff + 1)
    data['clicks_per_active_day'] = data.vle_clicks / data.active_days.clip(lower=1)
    data['activity_trend'] = (data.week_0_clicks - data.week_1_clicks) / (data.week_0_clicks + data.week_1_clicks + 1)
    data['recent_28_clicks'] = data[[f'week_{w}_clicks' for w in range(4)]].sum(axis=1)
    data['recent_activity_share'] = data.recent_28_clicks / data.vle_clicks.clip(lower=1)
    data['late_submission_rate'] = data.late_submissions / data.assessment_count.replace(0, np.nan)
    if not use_scores:
        data[SCORES] = np.nan
    data[CAT] = data[CAT].fillna('Unknown')
    features = [c for c in data.columns if c not in ['id_student', 'code_presentation', 'final_result'] and (use_scores or c not in SCORES)]
    data['cutoff_day'] = cutoff
    return data.reset_index(drop=True), features


def make_model(name, features):
    numeric = [c for c in features if c not in CAT]
    prep = ColumnTransformer([
        ('num', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True), numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)])
    if name == 'Random Forest':
        clf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=4, n_jobs=2, random_state=SEED)
    elif name == 'Extra Trees':
        clf = ExtraTreesClassifier(n_estimators=250, min_samples_leaf=4, max_features=.8,
            n_jobs=4, random_state=SEED)
    elif name.startswith('CatBoost'):
        depth = int(name.split()[1])
        iterations, rate = (800, .035) if 'Long' in name else (450, .06)
        clf = CatBoostAdapter(iterations=iterations,
            depth=depth, learning_rate=rate,
            thread_count=4, random_state=SEED)
    else:
        clf = HistGradientBoostingClassifier(max_iter=180, learning_rate=.08, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2, class_weight='balanced' if name == 'Balanced HGB' else None,
            early_stopping=False, random_state=SEED)
    return Pipeline([('preprocessor', prep), ('classifier', clf)])


def metrics(y, pred):
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(y, pred, average='weighted', zero_division=0)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred))}


def fit_task(X, y, features, tr, va, dev, test, metric, filename):
    results, valid_probs = [], {}
    names = ['Random Forest', 'HGB', 'Balanced HGB', 'Extra Trees',
             'CatBoost 4', 'CatBoost 6', 'CatBoost 8', 'CatBoost 6 Long']
    classes = np.sort(y.unique())
    for name in names:
        model = make_model(name, features)
        model.fit(X.iloc[tr], y.iloc[tr])
        order = [list(model.classes_).index(c) for c in classes]
        prob = model.predict_proba(X.iloc[va])[:, order]
        valid_probs[name] = prob
        result = {'model': name, **metrics(y.iloc[va], classes[prob.argmax(axis=1)])}
        results.append(result)
        print(result, flush=True)
    ranked = sorted(results, key=lambda r: r[metric], reverse=True)
    configs = {name: ([name], [1.0]) for name in names}
    top = [r['model'] for r in ranked[:3]]
    for n in (2, 3):
        for weights in ([1.0]*n, [2.0]+[1.0]*(n-1)):
            members = top[:n]
            label = 'Ensemble ' + '+'.join(members) + ' ' + str(weights)
            p = sum(w*valid_probs[m] for m,w in zip(members,weights)) / sum(weights)
            result = {'model': label, **metrics(y.iloc[va], classes[p.argmax(axis=1)])}
            results.append(result)
            configs[label] = (members, weights)
            print(result, flush=True)
    best = max(results, key=lambda r: r[metric])['model']
    members, weights = configs[best]
    fitted = []
    for name in members:
        candidate = make_model(name, features)
        candidate.fit(X.iloc[dev], y.iloc[dev])
        fitted.append(candidate)
    model = fitted[0] if len(fitted) == 1 else ProbabilityEnsemble(fitted, weights)
    pred = np.asarray(model.predict(X.iloc[test])).ravel()
    actual = y.iloc[test]
    joblib.dump(model, MODELS / filename)
    info = {'model_name': best, 'classes': model.classes_.tolist(), **metrics(actual, pred),
            'baseline_accuracy': float((actual == y.iloc[dev].mode().iloc[0]).mean()),
            'classification_report': classification_report(actual, pred, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(actual, pred, labels=model.classes_).tolist(),
            'model_comparison': results, 'selection_metric': metric}
    if filename == 'trained_model.pkl':
        sample = X.iloc[test].sample(n=min(1000, len(test)), random_state=SEED)
        values = permutation_importance(model, sample, y.loc[sample.index],
            scoring=lambda estimator, xx, yy: accuracy_score(yy, np.asarray(estimator.predict(xx)).ravel()), n_repeats=2, random_state=SEED, n_jobs=1)
        info['feature_importance'] = dict(zip(features, values.importances_mean.tolist()))
        pd.DataFrame({'feature': features, 'importance': values.importances_mean}).sort_values(
            'importance', ascending=False).to_csv(MODELS / 'feature_importance.csv', index=False)
    print('\nBest:', best, '\n', classification_report(actual, pred, zero_division=0), flush=True)
    return info


def train_model(cutoff=56, use_scores=False, selection_metric='accuracy'):
    MODELS.mkdir(exist_ok=True)
    data, features = prepare_features(cutoff, use_scores)
    X, y, groups = data[features], data.final_result, data.id_student
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev, test = next(outer.split(X, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    t, v = next(inner.split(X.iloc[dev], y.iloc[dev], groups.iloc[dev]))
    tr, va = dev[t], dev[v]
    assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
    assert set(groups.iloc[dev]).isdisjoint(groups.iloc[test])
    print('Rows:', len(data), 'Features:', len(features), 'Cutoff:', cutoff, flush=True)
    print(y.value_counts(), flush=True)
    print('\nMULTICLASS MODEL', flush=True)
    info = fit_task(X, y, features, tr, va, dev, test, selection_metric, 'trained_model.pkl')
    print('\nBINARY RISK MODEL', flush=True)
    risk_y = y.isin(['Fail', 'Withdrawn']).map({True: 'At Risk', False: 'Not At Risk'})
    risk_info = fit_task(X, risk_y, features, tr, va, dev, test, selection_metric, 'risk_model.pkl')
    info.update(features=features, cutoff_day=cutoff, score_proxy_enabled=use_scores,
                training_rows=len(dev), validation_rows=len(va), testing_rows=len(test),
                split_strategy='student_grouped_holdout', risk_model=risk_info)
    data.to_csv(BASE / 'data' / 'processed_features.csv', index=False)
    pd.DataFrame(info['model_comparison']).to_csv(MODELS / 'model_comparison.csv', index=False)
    pd.DataFrame(risk_info['model_comparison']).to_csv(MODELS / 'risk_model_comparison.csv', index=False)
    (MODELS / 'model_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('Performance accuracy:', info['accuracy'], 'Risk accuracy:', risk_info['accuracy'], flush=True)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['regression', 'classification'], default='regression')
    parser.add_argument('--cutoff', type=int, default=56)
    parser.add_argument('--use-score-proxy', action='store_true')
    parser.add_argument('--selection-metric', choices=['accuracy', 'macro_f1', 'weighted_f1', 'balanced_accuracy'], default='accuracy')
    args = parser.parse_args()
    if args.task == 'regression':
        from train_regression import train
        train()
    else:
        if not 0 <= args.cutoff <= 240:
            parser.error('Use a cutoff between 0 and 240 days; later days may no longer be prospective.')
        train_model(args.cutoff, args.use_score_proxy, args.selection_metric)
