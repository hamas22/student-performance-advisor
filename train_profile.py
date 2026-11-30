"""Train separate five-feature models using the current processed OULAD data.
Does NOT overwrite trained_model.pkl, risk_model.pkl or model_info.json.
"""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from student_profiles import DATA, FORM_MODEL, FEATURES, model_context


def candidates():
    return {
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=5, n_jobs=2, random_state=42),
        'Histogram Gradient Boosting': HistGradientBoostingClassifier(max_iter=180, max_leaf_nodes=31, l2_regularization=2, random_state=42),
    }


def pipeline(clf):
    return Pipeline([('preprocess', SimpleImputer(strategy='median')), ('classifier', clf)])


def train():
    cutoff, fingerprint = model_context()
    data = pd.read_csv(DATA)
    needed = set(FEATURES + ['cutoff_day', 'final_result', 'id_student'])
    if not needed.issubset(data.columns) or not data.cutoff_day.eq(cutoff).all():
        raise ValueError('Run your updated main train.py first; its processed data must match model_info.json.')
    # Only train on scored students who could actually fill this form.
    data = data.dropna(subset=FEATURES).copy()
    data = data[data.average_score.between(0,100) & data.assessment_count.gt(0) &
                data.final_result.isin(['Distinction','Fail','Pass','Withdrawn'])].reset_index(drop=True)
    X, y, groups = data[FEATURES], data.final_result, data.id_student
    if len(data) < 100 or y.nunique() != 4:
        raise ValueError('Insufficient scored training data. Use a suitable cutoff with score proxy enabled.')
    dev, test = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X,y,groups))
    t,v = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42).split(X.iloc[dev],y.iloc[dev],groups.iloc[dev]))
    tr, va = dev[t], dev[v]
    assert set(groups.iloc[dev]).isdisjoint(groups.iloc[test])
    assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
    bundle = dict(features=FEATURES, fingerprint=fingerprint, cutoff_day=cutoff, metrics={})
    for task, target in [('performance',y), ('risk', y.isin(['Fail','Withdrawn']).map({True:'At Risk',False:'Not At Risk'}))]:
        scores = {}
        for name, clf in candidates().items():
            model = pipeline(clf).fit(X.iloc[tr], target.iloc[tr])
            scores[name] = accuracy_score(target.iloc[va], model.predict(X.iloc[va]))
        name = max(scores, key=scores.get)
        model = pipeline(candidates()[name]).fit(X.iloc[dev],target.iloc[dev])
        pred = model.predict(X.iloc[test])
        acc = accuracy_score(target.iloc[test],pred)
        bundle[task] = model
        bundle['metrics'][task] = {'model':name,'accuracy':float(acc),'validation':scores}
        print(f'{task}: {name}, independent grouped test accuracy = {acc:.2%}')
        print(classification_report(target.iloc[test],pred,zero_division=0))
    temp = FORM_MODEL.with_suffix('.tmp')
    joblib.dump(bundle,temp)
    temp.replace(FORM_MODEL)
    print('Saved:', FORM_MODEL, '| cutoff:', cutoff, '| scored rows:', len(data))
    return bundle['metrics']


if __name__ == '__main__':
    train()
