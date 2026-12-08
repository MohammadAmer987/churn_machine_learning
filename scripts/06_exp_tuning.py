"""Experiment 3 - Hyperparameter tuning with cross-validation, and
under/overfitting shown with training vs validation curves.

Part A: validation curves (one hyperparameter at a time, train vs validation AUC)
Part B: GridSearchCV for every model (selection metric: ROC-AUC, 5-fold CV)
Part C: learning curve of the decision tree (deep vs. tuned)

Run:  python scripts/06_exp_tuning.py
"""
import json
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     learning_curve, validation_curve)

from src import config as C
from src.data import load_train
from src.models import base_models
from src.preprocess import make_pipeline

warnings.filterwarnings("ignore", category=ConvergenceWarning)
X, y = load_train()
cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
M = base_models()

# ---------------------------------------------------------------- Part A
curves = {
    "KNN (scratch)": ("n_neighbors", [1, 3, 5, 9, 15, 25, 41, 61, 101, 151, 251, 501], "log"),
    "Decision Tree": ("max_depth", [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25], "linear"),
    "Random Forest": ("min_samples_leaf", [1, 2, 5, 10, 20, 50, 100, 200, 400], "log"),
    "SVM (RBF)": ("C", [0.001, 0.01, 0.1, 1, 10, 100], "log"),
    "Logistic Regression": ("C", [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100], "log"),
}
vc_rows = []
fig, axes = plt.subplots(1, len(curves), figsize=(20, 3.8))
for ax, (name, (param, values, xscale)) in zip(axes, curves.items()):
    model = M[name]
    if name == "Random Forest":
        model = model.set_params(n_estimators=150)
    tr, va = validation_curve(make_pipeline(model), X, y, param_name=f"model__{param}",
                              param_range=values, cv=cv, scoring="roc_auc", n_jobs=1)
    for v, t, s in zip(values, tr, va):
        vc_rows.append({"model": name, "param": param, "value": v,
                        "train_auc": t.mean(), "val_auc": s.mean(), "val_std": s.std(),
                        "gap": t.mean() - s.mean()})
    ax.plot(values, tr.mean(1), "o-", label="training", color="#E45756")
    ax.plot(values, va.mean(1), "o-", label="validation (CV)", color="#4C78A8")
    ax.fill_between(values, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=.2, color="#4C78A8")
    best = values[int(np.argmax(va.mean(1)))]
    ax.axvline(best, ls=":", c="k")
    ax.set_xscale(xscale); ax.set_xlabel(param); ax.set_title(name); ax.set_ylim(.6, 1.01)
    print(f"{name}: best {param}={best}  val AUC={va.mean(1).max():.3f}")
axes[0].set_ylabel("ROC-AUC"); axes[0].legend(fontsize=8)
fig.suptitle("Validation curves (dotted line = best validation AUC). Both curves low = underfitting; "
             "large train-validation gap = overfitting", fontsize=10)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp3_validation_curves.png", dpi=130); plt.close(fig)
pd.DataFrame(vc_rows).round(4).to_csv(C.TABLE_DIR / "exp3_validation_curves.csv", index=False)

# ---------------------------------------------------------------- Part B
grids = {
    "KNN (scratch)": {"model__n_neighbors": [15, 25, 41, 61, 101, 151],
                      "model__weights": ["uniform", "distance"],
                      "model__metric": ["euclidean", "manhattan"]},
    "KNN (sklearn)": {"model__n_neighbors": [15, 25, 41, 61, 101, 151],
                      "model__weights": ["uniform", "distance"],
                      "model__metric": ["euclidean", "manhattan"]},
    "Naive Bayes": {"model__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 0.1, 0.3, 1.0]},
    "Decision Tree": {"model__max_depth": [3, 4, 5, 6, 7, 8, 10],
                      "model__min_samples_leaf": [1, 10, 25, 50, 100],
                      "model__criterion": ["gini", "entropy"]},
    "Random Forest": {"model__n_estimators": [300],
                      "model__max_depth": [6, 8, 10, None],
                      "model__min_samples_leaf": [5, 10, 20, 40],
                      "model__max_features": ["sqrt", 0.3]},
    "Logistic Regression": {"model__C": [0.001, 0.01, 0.03, 0.1, 0.3, 1, 10],
                            "model__l1_ratio": [0.0, 1.0],
                            "model__solver": ["saga"]},
    "SVM (RBF)": {"model__C": [0.1, 0.3, 1, 3],
                  "model__gamma": ["scale", 0.003, 0.01, 0.03]},
}
best_params, gs_rows = {}, []
for name, grid in grids.items():
    gs = GridSearchCV(make_pipeline(M[name]), grid, cv=cv, scoring="roc_auc",
                      return_train_score=True, n_jobs=-1 if "scratch" not in name else 1)
    gs.fit(X, y)
    i = gs.best_index_
    best_params[name] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    default_auc = None
    gs_rows.append({"model": name, "n_configs": len(gs.cv_results_["params"]),
                    "best_val_auc": gs.best_score_, "best_val_std": gs.cv_results_["std_test_score"][i],
                    "train_auc_at_best": gs.cv_results_["mean_train_score"][i],
                    "best_params": json.dumps(best_params[name])})
    print(f"{name:20s} best CV AUC={gs.best_score_:.4f}  {best_params[name]}")
    pd.DataFrame(gs.cv_results_).to_csv(C.TABLE_DIR / f"grid_{name.split()[0].lower()}_{'scratch' if 'scratch' in name else 'lib'}.csv", index=False)

pd.DataFrame(gs_rows).round(4).to_csv(C.TABLE_DIR / "exp3_grid_search.csv", index=False)
(C.MODEL_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2, default=str))

# ---------------------------------------------------------------- Part C
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, (title, depth) in zip(axes, (("Decision tree, unlimited depth (overfits)", None),
                                     (f"Decision tree, tuned (max_depth={best_params['Decision Tree']['max_depth']})",
                                      best_params["Decision Tree"]["max_depth"]))):
    params = dict(best_params["Decision Tree"]) if depth else {"max_depth": None}
    model = M["Decision Tree"].set_params(**params)
    sizes, tr, va = learning_curve(make_pipeline(model), X, y, cv=cv, scoring="roc_auc",
                                   train_sizes=np.linspace(.1, 1, 8), shuffle=True,
                                   random_state=C.RANDOM_STATE)
    ax.plot(sizes, tr.mean(1), "o-", c="#E45756", label="training")
    ax.plot(sizes, va.mean(1), "o-", c="#4C78A8", label="validation (CV)")
    ax.set_ylim(.6, 1.01); ax.set_xlabel("training examples"); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
axes[0].set_ylabel("ROC-AUC")
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp3_learning_curves.png", dpi=130); plt.close(fig)
print("saved best_params.json")
