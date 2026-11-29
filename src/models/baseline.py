"""Baseline aturan sederhana: "besok ada hotspot bila hari ini ada hotspot di sel itu"."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class PersistenceClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = (np.asarray(X["hs_lag1"], dtype=float) > 0).astype(float)
        # sedikit sinyal dari tetangga agar kurva PR tidak hanya 2 titik
        p = np.clip(p * 0.9 + 0.1 * (np.asarray(X["hs_nbr_lag1"], dtype=float) > 0), 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
