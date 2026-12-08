"""Unit tests for the from-scratch KNN.   Run:  python -m pytest -q"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from src.knn_scratch import KNNScratch


def test_toy_example_by_hand():
    X = np.array([[1, 1], [2, 1], [4, 4], [5, 4], [1, 2]], dtype=float)
    y = np.array([0, 0, 1, 1, 1])
    m = KNNScratch(n_neighbors=3).fit(X, y)
    _, idx = m.kneighbors([[1.5, 1.5]])
    assert set(idx[0]) == {0, 1, 4}
    assert np.isclose(m.predict_proba([[1.5, 1.5]])[0, 1], 1 / 3)
    assert m.predict([[1.5, 1.5]])[0] == 0
    assert m.predict([[4.5, 4.0]])[0] == 1


def test_matches_sklearn_on_continuous_data():
    rng = np.random.default_rng(0)          # continuous data -> no distance ties
    X, Q = rng.normal(size=(300, 6)), rng.normal(size=(100, 6))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    for k in (1, 7, 25):
        for w in ("uniform", "distance"):
            for metric in ("euclidean", "manhattan"):
                a = KNNScratch(k, weights=w, metric=metric).fit(X, y)
                b = KNeighborsClassifier(k, weights=w, metric=metric, algorithm="brute").fit(X, y)
                np.testing.assert_allclose(a.predict_proba(Q), b.predict_proba(Q), atol=1e-10)
                np.testing.assert_array_equal(a.kneighbors(Q)[1], b.kneighbors(Q)[1])


def test_exact_match_distance_weighting():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    y = np.array([1, 0, 0])
    m = KNNScratch(3, weights="distance").fit(X, y)
    assert m.predict_proba([[0.0, 0.0]])[0, 1] == 1.0
