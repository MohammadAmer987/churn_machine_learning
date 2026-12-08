"""K-Nearest Neighbours implemented from scratch with NumPy.

The class follows the scikit-learn estimator interface (fit / predict /
predict_proba / get_params) so it can be dropped into the same Pipeline,
cross-validation and grid search as the library models. All the actual
learning and prediction logic below is plain NumPy.

Algorithm (for every query point q):
  1. compute the distance from q to every training point
  2. take the indices of the k smallest distances
  3. vote: P(churn | q) = (weighted) share of the k neighbours that churned
  4. predict class 1 if that share > 0.5 (or > a chosen threshold)
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class KNNScratch(ClassifierMixin, BaseEstimator):
    def __init__(self, n_neighbors=5, weights="uniform", metric="euclidean",
                 batch_size=512):
        self.n_neighbors = n_neighbors
        self.weights = weights          # "uniform" or "distance"
        self.metric = metric            # "euclidean" or "manhattan"
        self.batch_size = batch_size    # rows of queries processed at once (memory)

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        # KNN is a "lazy" learner: training = memorising the data.
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D and have the same length as y")
        if self.n_neighbors < 1 or self.n_neighbors > len(X):
            raise ValueError("n_neighbors must be in [1, n_samples]")
        self.classes_, self._y_idx = np.unique(y, return_inverse=True)
        self._X = X
        self._sq_norms = np.einsum("ij,ij->i", X, X)   # ||x||^2, reused for every query
        self.n_features_in_ = X.shape[1]
        return self

    # ------------------------------------------------------------ distances
    def _distances(self, Q):
        """Distance matrix of shape (n_queries, n_train)."""
        if self.metric == "euclidean":
            # ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x   (vectorised, no Python loop)
            q_sq = np.einsum("ij,ij->i", Q, Q)[:, None]
            d2 = q_sq + self._sq_norms[None, :] - 2.0 * Q @ self._X.T
            np.maximum(d2, 0.0, out=d2)          # remove tiny negative rounding errors
            return np.sqrt(d2)
        if self.metric == "manhattan":
            # sum_j |q_j - x_j| ; done 32 queries at a time to keep the 3-D array small
            return np.vstack([np.abs(Q[s:s + 32, None, :] - self._X[None, :, :]).sum(axis=2)
                              for s in range(0, len(Q), 32)])
        raise ValueError(f"unknown metric {self.metric!r}")

    def kneighbors(self, X):
        """Return (distances, indices) of the k nearest training points,
        sorted from nearest to farthest."""
        X = np.asarray(X, dtype=np.float64)
        k = self.n_neighbors
        all_d, all_i = [], []
        for start in range(0, len(X), self.batch_size):
            D = self._distances(X[start:start + self.batch_size])
            # argpartition finds the k smallest in O(n) per row, then we sort only those k
            idx = np.argpartition(D, kth=k - 1, axis=1)[:, :k]
            d = np.take_along_axis(D, idx, axis=1)
            order = np.argsort(d, axis=1, kind="stable")
            all_i.append(np.take_along_axis(idx, order, axis=1))
            all_d.append(np.take_along_axis(d, order, axis=1))
        return np.vstack(all_d), np.vstack(all_i)

    # ------------------------------------------------------------- predict
    def predict_proba(self, X):
        dist, idx = self.kneighbors(X)
        neigh_labels = self._y_idx[idx]                       # (n_queries, k)
        if self.weights == "uniform":
            w = np.ones_like(dist)
        elif self.weights == "distance":
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            # an exact match (distance 0) gets all the weight, like sklearn
            zero = np.isinf(w)
            rows = zero.any(axis=1)
            w[rows] = zero[rows].astype(float)
        else:
            raise ValueError(f"unknown weights {self.weights!r}")

        n_classes = len(self.classes_)
        proba = np.zeros((len(dist), n_classes))
        for c in range(n_classes):
            proba[:, c] = (w * (neigh_labels == c)).sum(axis=1)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba

    def predict(self, X):
        # argmax -> ties go to the first class (same convention as sklearn)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
