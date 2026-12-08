"""Experiment 1 - Raw vs scaled features for distance-based models.

Everything is identical except whether StandardScaler is applied to the
three numeric columns. Trees and Naive Bayes are included as controls
(they should be (almost) unaffected).

Run:  python scripts/04_exp_scaling.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from src import config as C
from src.data import load_train
from src.models import base_models
from src.preprocess import make_preprocessor, make_pipeline

X, y = load_train()
cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
models = base_models()
names = ["KNN (scratch)", "KNN (sklearn)", "SVM (RBF)", "Logistic Regression",
         "Decision Tree", "Naive Bayes"]

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
# NOTE: unscaled Logistic Regression hits the lbfgs iteration limit on every
# fold (TotalCharges up to ~8,700 makes the loss surface badly conditioned).
# Scaling is therefore also an *optimisation* issue, not only a distance one.

rows = []
for name in names:
    for scale in (False, True):
        r = cross_validate(make_pipeline(models[name], scale=scale), X, y, cv=cv,
                           scoring=["roc_auc", "f1", "recall", "accuracy"])
        rows.append({"model": name, "scaled": scale,
                     **{m: r[f"test_{m}"].mean() for m in ("roc_auc", "f1", "recall", "accuracy")}})
        print(f"{name:22s} scaled={scale!s:5s} AUC={rows[-1]['roc_auc']:.3f} F1={rows[-1]['f1']:.3f}")
res = pd.DataFrame(rows)
res.round(4).to_csv(C.TABLE_DIR / "exp1_scaling.csv", index=False)

# --- Why? Share of the squared Euclidean distance contributed by each feature group
def distance_share(scale):
    Z = make_preprocessor(scale=scale).fit_transform(X)
    names_out = make_preprocessor(scale=scale).fit(X).get_feature_names_out()
    rng = np.random.default_rng(C.RANDOM_STATE)
    i, j = rng.integers(0, len(Z), 20000), rng.integers(0, len(Z), 20000)
    sq = ((Z[i] - Z[j]) ** 2).mean(axis=0)
    share = pd.Series(sq / sq.sum(), index=names_out)
    groups = {c: share[c] for c in C.NUMERIC_FEATURES}
    groups["all 42 binary/one-hot columns"] = share.drop(C.NUMERIC_FEATURES).sum()
    return pd.Series(groups)

share = pd.DataFrame({"raw": distance_share(False), "scaled": distance_share(True)})
print("\nShare of squared distance per feature group:\n", (100 * share).round(2))
(100 * share).round(3).to_csv(C.TABLE_DIR / "exp1_distance_share.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
p = res.pivot(index="model", columns="scaled", values="roc_auc").loc[names]
x = np.arange(len(names))
axes[0].bar(x - .2, p[False], .4, label="raw", color="#E45756")
axes[0].bar(x + .2, p[True], .4, label="scaled", color="#4C78A8")
axes[0].set_xticks(x, [n.replace(" ", "\n", 1) for n in names], fontsize=8)
axes[0].set_ylim(.5, .9); axes[0].set_ylabel("CV ROC-AUC"); axes[0].legend()
axes[0].set_title("Raw vs scaled numeric features")
(100 * share).T.plot(kind="bar", stacked=True, ax=axes[1], rot=0,
                     color=["#4C78A8", "#72B7B2", "#E45756", "#BAB0AC"])
axes[1].set_ylabel("% of squared Euclidean distance")
axes[1].set_title("Which features dominate the KNN distance?")
axes[1].legend(fontsize=8, loc="center right")
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp1_scaling.png", dpi=130); plt.close(fig)
