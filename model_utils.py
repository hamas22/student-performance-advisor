import numpy as np
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class CatBoostAdapter(ClassifierMixin, BaseEstimator):
    """Expose CatBoost as a scikit-learn-compatible classifier."""

    def __init__(self, depth=6, iterations=450, learning_rate=0.06,
                 random_state=42, thread_count=4):
        self.depth = depth
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.thread_count = thread_count

    def fit(self, X, y):
        self.model_ = CatBoostClassifier(
            depth=self.depth, iterations=self.iterations,
            learning_rate=self.learning_rate, random_seed=self.random_state,
            thread_count=self.thread_count, verbose=False,
            allow_writing_files=False
        )
        self.model_.fit(X, y)
        self.classes_ = np.asarray(self.model_.classes_)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(X)).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class ProbabilityEnsemble(ClassifierMixin, BaseEstimator):
    """Fitted pipelines with validation-selected, nonnegative probability weights."""

    def __init__(self, models, weights):
        self.models = models
        self.weights = weights
        self.classes_ = np.asarray(models[0].classes_)
        for model in models:
            if set(model.classes_) != set(self.classes_):
                raise ValueError('Ensemble models have different classes.')

    def fit(self, X, y):
        for model in self.models:
            model.fit(X, y)
        self.classes_ = np.asarray(self.models[0].classes_)
        return self

    def predict_proba(self, X):
        p = np.zeros((len(X), len(self.classes_)))
        for model, weight in zip(self.models, self.weights):
            order = [list(model.classes_).index(c) for c in self.classes_]
            p += weight * model.predict_proba(X)[:, order]
        return p / sum(self.weights)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
