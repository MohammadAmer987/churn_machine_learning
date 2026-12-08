"""Model zoo and shared evaluation helpers."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .knn_scratch import KNNScratch

RS = C.RANDOM_STATE


class ContractRuleBaseline(ClassifierMixin, BaseEstimator):
    """A 'domain-knowledge' baseline: predict churn for every
    month-to-month customer. Any ML model must beat this to be worth it."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = (pd.DataFrame(X)["Contract"] == "Month-to-month").astype(float).to_numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def base_models():
    """Default (untuned) models. Names are used as table row labels."""
    return {
        "KNN (scratch)": KNNScratch(n_neighbors=5),
        "KNN (sklearn)": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=RS),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RS),
        "SVM (RBF)": SVC(kernel="rbf", random_state=RS),   # scores = decision_function
    }


def baselines():
    return {
        "Baseline: majority class": DummyClassifier(strategy="most_frequent"),
        "Baseline: month-to-month rule": ContractRuleBaseline(),
    }


def scores_of(model, X):
    """Continuous score for the positive class (probability if available)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def expected_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (C.COST_FP * fp + C.COST_FN * fn) / len(y_true)


def metric_row(y_true, score, threshold=0.5):
    y_pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y_true, score)
    except ValueError:
        auc = np.nan
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
        "cost_per_customer": (C.COST_FP * fp + C.COST_FN * fn) / len(y_true),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def best_threshold(y_true, score, grid=None):
    """Threshold that minimises expected cost on VALIDATION scores."""
    if grid is None:
        # works for probabilities AND for SVM decision values: candidate
        # thresholds are quantiles of the validation scores themselves
        grid = np.unique(np.quantile(score, np.linspace(0, 1, 401)))
    costs = [expected_cost(y_true, (score >= t).astype(int)) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i]), np.array(costs), grid
