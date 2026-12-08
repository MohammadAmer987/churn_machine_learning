"""Step 2 - Verify the from-scratch KNN against sklearn on identical inputs.

Same preprocessed training data, same queries, several k / weights / metric
settings. We compare neighbour indices, probabilities and predictions.

Run:  python scripts/02_verify_knn.py
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from src import config as C
from src.data import load_train
from src.knn_scratch import KNNScratch
from src.preprocess import make_preprocessor

# Use ONLY training data: split it into an inner fit/query part.
X, y = load_train()
X_fit, X_q, y_fit, y_q = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=C.RANDOM_STATE)
prep = make_preprocessor(scale=True).fit(X_fit)
A, B = prep.transform(X_fit), prep.transform(X_q)

rows = []
for k in (1, 5, 15, 51):
    for weights in ("uniform", "distance"):
        for metric in ("euclidean", "manhattan"):
            mine = KNNScratch(n_neighbors=k, weights=weights, metric=metric).fit(A, y_fit)
            ref = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric,
                                       algorithm="brute").fit(A, y_fit)
            t0 = time.perf_counter(); p_mine = mine.predict_proba(B); t_mine = time.perf_counter() - t0
            t0 = time.perf_counter(); p_ref = ref.predict_proba(B); t_ref = time.perf_counter() - t0
            d_mine, i_mine = mine.kneighbors(B)
            d_ref, i_ref = ref.kneighbors(B)
            rows.append({
                "k": k, "weights": weights, "metric": metric,
                "max|dist diff|": float(np.abs(d_mine - d_ref).max()),
                "same neighbour set %": 100 * np.mean([set(a) == set(b) for a, b in zip(i_mine, i_ref)]),
                "max|proba diff|": float(np.abs(p_mine - p_ref).max()),
                "prediction agreement %": 100 * np.mean(mine.predict(B) == ref.predict(B)),
                "scratch time s": round(t_mine, 3), "sklearn time s": round(t_ref, 3),
            })

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
res.to_csv(C.TABLE_DIR / "knn_verification.csv", index=False)

# Explain any disagreement: are differing neighbour sets only due to ties?
mine = KNNScratch(n_neighbors=5).fit(A, y_fit)
ref = KNeighborsClassifier(n_neighbors=5, algorithm="brute").fit(A, y_fit)
d1, i1 = mine.kneighbors(B); d2, i2 = ref.kneighbors(B)
diff = [j for j in range(len(B)) if set(i1[j]) != set(i2[j])]
tie_explained = 0
for j in diff:
    # a tie: the k-th distance equals the (k+1)-th distance, so either point is a valid neighbour
    D = np.sqrt(((A - B[j]) ** 2).sum(1)); s = np.sort(D)
    tie_explained += np.isclose(s[4], s[5])
msg = (f"\nk=5 euclidean: {len(diff)} of {len(B)} queries have a different neighbour set; "
       f"{tie_explained} of them are exact distance ties at the k-th position.")
print(msg)
(C.RESULTS_DIR / "knn_verification.txt").write_text(res.to_string(index=False) + msg)

# A tiny hand-traceable example for the oral defense
toy_X = np.array([[1.0, 1.0], [2.0, 1.0], [4.0, 4.0], [5.0, 4.0], [1.0, 2.0]])
toy_y = np.array([0, 0, 1, 1, 1])
q = np.array([[1.5, 1.5]])
m = KNNScratch(n_neighbors=3).fit(toy_X, toy_y)
d, i = m.kneighbors(q)
print("\nToy example (trace by hand):")
print(" distances to all points:", np.round(np.sqrt(((toy_X - q) ** 2).sum(1)), 3))
print(" 3 nearest indices:", i[0], "labels:", toy_y[i[0]], "P(churn) =", m.predict_proba(q)[0, 1])
