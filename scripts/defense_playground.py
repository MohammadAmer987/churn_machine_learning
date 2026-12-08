"""Defense playground - quickly test an instructor-selected change.

Examples (run from the project root):
  python scripts/defense_playground.py --model knn --k 1
  python scripts/defense_playground.py --model knn --k 101 --no-scale
  python scripts/defense_playground.py --model tree --depth 2
  python scripts/defense_playground.py --model tree --depth 20
  python scripts/defense_playground.py --model rf --drop Contract tenure
  python scripts/defense_playground.py --model rf --threshold 0.5
  python scripts/defense_playground.py --model knn --k 5 --trace 3   # trace one prediction

Prints 5-fold CV metrics on the training set (training vs validation AUC, to
show over/underfitting) and, with --test, the metrics on the holdout set.
"""
import argparse
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier

from src import config as C
from src.data import load_test, load_train
from src.knn_scratch import KNNScratch
from src.models import metric_row
from src.preprocess import make_pipeline

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["knn", "tree", "rf", "lr"], default="knn")
ap.add_argument("--k", type=int, default=101)
ap.add_argument("--weights", default="uniform")
ap.add_argument("--metric", default="euclidean")
ap.add_argument("--depth", type=int, default=6)
ap.add_argument("--leaf", type=int, default=None, help="min_samples_leaf")
ap.add_argument("--C", type=float, default=10.0)
ap.add_argument("--threshold", type=float, default=None, help="default: cost-optimal on validation")
ap.add_argument("--drop", nargs="*", default=[], help="input features to remove")
ap.add_argument("--no-scale", action="store_true")
ap.add_argument("--test", action="store_true", help="also evaluate on the holdout test set")
ap.add_argument("--trace", type=int, default=None, help="index of a test row to trace (KNN only)")
a = ap.parse_args()

# --- apply feature removal by editing the feature lists used by the pipeline
for f in a.drop:
    for lst in (C.NUMERIC_FEATURES, C.BINARY_FEATURES, C.CATEGORICAL_FEATURES, C.ALL_FEATURES):
        if f in lst:
            lst.remove(f)

if a.model == "knn":
    model = KNNScratch(n_neighbors=a.k, weights=a.weights, metric=a.metric)
elif a.model == "tree":
    model = DecisionTreeClassifier(max_depth=a.depth, min_samples_leaf=a.leaf or 100,
                                   random_state=C.RANDOM_STATE)
elif a.model == "rf":
    model = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=a.leaf or 20,
                                   random_state=C.RANDOM_STATE, n_jobs=-1)
else:
    model = LogisticRegression(C=a.C, max_iter=5000, random_state=C.RANDOM_STATE)

pipe = make_pipeline(model, scale=not a.no_scale)
X, y = load_train()
X = X[C.ALL_FEATURES]
cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
r = cross_validate(pipe, X, y, cv=cv, scoring="roc_auc", return_train_score=True)
oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
if a.threshold is None:
    grid = np.linspace(0.02, 0.98, 97)
    thr = float(grid[np.argmin([metric_row(y, oof, t)["cost_per_customer"] for t in grid])])
else:
    thr = a.threshold
v = metric_row(y, oof, thr)
print(f"\nConfig: {vars(a)}")
print(f"Features used: {len(C.ALL_FEATURES)} -> {C.ALL_FEATURES if a.drop else 'all 19'}")
print(f"Train AUC {r['train_score'].mean():.3f} | Validation AUC {r['test_score'].mean():.3f} "
      f"(gap {r['train_score'].mean() - r['test_score'].mean():+.3f})")
print(f"Validation @ threshold {thr:.2f}: recall {v['recall']:.3f}  precision {v['precision']:.3f}  "
      f"F1 {v['f1']:.3f}  cost/customer {v['cost_per_customer']:.3f}  "
      f"[TN {v['TN']} FP {v['FP']} FN {v['FN']} TP {v['TP']}]")

if a.test or a.trace is not None:
    X_te, y_te = load_test()
    X_te = X_te[C.ALL_FEATURES]
    pipe.fit(X, y)
    if a.test:
        t = metric_row(y_te, pipe.predict_proba(X_te)[:, 1], thr)
        print(f"TEST @ {thr:.2f}: recall {t['recall']:.3f}  precision {t['precision']:.3f}  "
              f"F1 {t['f1']:.3f}  AUC {t['roc_auc']:.3f}  cost {t['cost_per_customer']:.3f}")
    if a.trace is not None and a.model == "knn":
        q = pipe.named_steps["prep"].transform(X_te.iloc[[a.trace]])
        knn = pipe.named_steps["model"]
        d, i = knn.kneighbors(q)
        show = min(a.k, 10)
        print(f"\nTrace test row {a.trace} (true label {y_te[a.trace]}):")
        print(X_te.iloc[a.trace].to_string())
        print(f"nearest {show} of {a.k} neighbours: distances {np.round(d[0, :show], 3)}")
        print(f"their labels: {y[i[0, :show]]}")
        p = y[i[0]].mean()
        print(f"P(churn) = {int(y[i[0]].sum())}/{a.k} = {p:.3f} -> "
              f"{'CHURN (contact)' if p >= thr else 'stay (no action)'} at threshold {thr:.2f}")
