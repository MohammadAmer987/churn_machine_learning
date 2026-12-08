"""Step 3 - Compare all classifiers (default settings) against baselines
using stratified 5-fold cross-validation on the TRAINING set only.

Run:  python scripts/03_compare_models.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from src import config as C
from src.data import load_train
from src.models import base_models, baselines
from src.preprocess import make_pipeline

X, y = load_train()
cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]

rows = []
candidates = {**baselines(), **base_models()}
for name, model in candidates.items():
    # the rule baseline reads the raw 'Contract' column, so it gets raw X
    est = model if "rule" in name else make_pipeline(model, scale=True)
    r = cross_validate(est, X, y, cv=cv, scoring=SCORING, return_train_score=True,
                       error_score="raise")
    row = {"model": name}
    for s in SCORING:
        row[f"{s}"] = r[f"test_{s}"].mean()
        row[f"{s}_std"] = r[f"test_{s}"].std()
    row["train_roc_auc"] = r["train_roc_auc"].mean()
    row["fit_time_s"] = r["fit_time"].mean()
    rows.append(row)
    print(f"{name:32s} AUC={row['roc_auc']:.3f}±{row['roc_auc_std']:.3f}  "
          f"F1={row['f1']:.3f}  recall={row['recall']:.3f}  acc={row['accuracy']:.3f}")

res = pd.DataFrame(rows)
res.round(4).to_csv(C.TABLE_DIR / "exp0_model_comparison_cv.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4.2))
r = res.sort_values("roc_auc")
ax.barh(r.model, r.roc_auc, xerr=r.roc_auc_std, color="#4C78A8", label="ROC-AUC")
ax.barh(r.model, r.f1, height=.35, color="#F58518", label="F1 (threshold 0.5)")
ax.set_xlim(0, 1); ax.axvline(.5, ls=":", c="grey"); ax.legend(loc="lower right")
ax.set_title("Default models vs baselines (5-fold CV on training set)")
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp0_model_comparison.png", dpi=130); plt.close(fig)
