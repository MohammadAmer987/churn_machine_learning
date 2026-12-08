"""Experiment 5 - Robustness to missing values, noise and distribution change.

All perturbations are applied to COPIES of the test set; the models are the
already-trained tuned pipelines (nothing is refitted). The decision threshold
stays at the value chosen on validation data, because that is what the
deployed system would do.

Run:  python scripts/08_exp_robustness.py   (after 07_threshold_and_test.py)
"""
import json
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src import config as C
from src.data import load_test, load_train
from src.models import base_models, metric_row, scores_of
from src.preprocess import make_pipeline

warnings.filterwarnings("ignore", category=ConvergenceWarning)
X, y = load_train()
X_te, y_te = load_test()
best_params = json.loads((C.MODEL_DIR / "best_params.json").read_text())
thr_tab = pd.read_csv(C.TABLE_DIR / "exp4_validation_thresholds.csv").set_index("model")
final_name = joblib.load(C.MODEL_DIR / "final_model.joblib")["model_name"]

NAMES = ["KNN (scratch)", "Naive Bayes", "Decision Tree", "Random Forest",
         "Logistic Regression", "SVM (RBF)"]
models = {n: make_pipeline(base_models()[n].set_params(**best_params[n])).fit(X, y) for n in NAMES}
score = lambda m, n, Xq: m.decision_function(Xq) if n.startswith("SVM") else scores_of(m, Xq)
REPEATS = 5


def evaluate(Xq, yq, tag, level):
    out = []
    for n, m in models.items():
        r = metric_row(yq, score(m, n, Xq), thr_tab.loc[n, "chosen_threshold"])
        out.append({"perturbation": tag, "level": level, "model": n, **r})
    return out


def add_missing(Xq, rate, rng):
    Xq = Xq.copy()
    mask = rng.random(Xq.shape) < rate
    for j, c in enumerate(Xq.columns):
        if Xq[c].dtype == object or str(Xq[c].dtype) in ("str", "string"):
            Xq[c] = Xq[c].astype(object)
        Xq.loc[mask[:, j], c] = np.nan
    return Xq


def add_noise(Xq, sigma, rng):
    Xq = Xq.copy()
    stds = X[C.NUMERIC_FEATURES].std()          # noise scale from TRAINING std
    for c in C.NUMERIC_FEATURES:
        Xq[c] = (Xq[c] + rng.normal(0, sigma * stds[c], len(Xq))).clip(lower=0)
    return Xq


rows = []
# 1) Missing values (MCAR) — imputers in the pipeline fill them
for rate in (0, .1, .2, .3, .5):
    for rep in range(REPEATS):
        rng = np.random.default_rng(C.RANDOM_STATE + rep)
        rows += evaluate(add_missing(X_te, rate, rng), y_te, "missing values (MCAR)", rate)
# 2) Gaussian noise on numeric features
for sigma in (0, .1, .25, .5, 1.0):
    for rep in range(REPEATS):
        rng = np.random.default_rng(C.RANDOM_STATE + rep)
        rows += evaluate(add_noise(X_te, sigma, rng), y_te, "numeric noise (x train std)", sigma)

# 3) Distribution changes (deterministic scenarios)
scen = {}
Xs = X_te.copy(); Xs["MonthlyCharges"] *= 1.2; Xs["TotalCharges"] *= 1.2
scen["price rise +20% (all customers)"] = (Xs, y_te)
m = X_te["tenure"] <= 12
scen["only new customers (tenure <= 12)"] = (X_te[m], y_te[m])
m = X_te["tenure"] > 48
scen["only loyal customers (tenure > 48)"] = (X_te[m], y_te[m])
m = X_te["Contract"] != "Month-to-month"
scen["only 1-2 year contracts"] = (X_te[m], y_te[m])
m = X_te["InternetService"] == "Fiber optic"
scen["only fiber-optic customers"] = (X_te[m], y_te[m])
Xs = X_te.copy(); Xs["PaymentMethod"] = "Mobile wallet"      # category never seen in training
scen["unseen PaymentMethod category"] = (Xs, y_te)
# prior shift: resample the test set to 50 % churn
rng = np.random.default_rng(C.RANDOM_STATE)
pos, neg = np.where(y_te == 1)[0], np.where(y_te == 0)[0]
idx = np.concatenate([pos, rng.choice(neg, len(pos), replace=False)])
scen["churn rate shifted to 50%"] = (X_te.iloc[idx], y_te[idx])

for tag, (Xq, yq) in scen.items():
    rows += [dict(r, n_rows=len(yq), churn_rate=yq.mean()) for r in evaluate(Xq, yq, tag, 1)]

res = pd.DataFrame(rows)
agg = (res.groupby(["perturbation", "level", "model"], sort=False)
          [["roc_auc", "recall", "precision", "f1", "cost_per_customer"]].mean().reset_index())
agg.round(4).to_csv(C.TABLE_DIR / "exp5_robustness.csv", index=False)

ref = agg[(agg.perturbation == "missing values (MCAR)") & (agg.level == 0)].set_index("model")
shift = agg[~agg.perturbation.str.startswith(("missing", "numeric"))].copy()
extra = res[~res.perturbation.str.startswith(("missing", "numeric"))].groupby("perturbation")[["n_rows", "churn_rate"]].first()
shift = shift.merge(extra, left_on="perturbation", right_index=True)
shift.round(3).to_csv(C.TABLE_DIR / "exp5_distribution_shift.csv", index=False)
pd.set_option("display.width", 220)
print(shift[shift.model == final_name].round(3).to_string(index=False))
print("\nClean test reference:\n", ref.round(3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (tag, metric) in zip(axes[:2], (("missing values (MCAR)", "roc_auc"),
                                        ("numeric noise (x train std)", "roc_auc"))):
    sub = agg[agg.perturbation == tag]
    for n in NAMES:
        s = sub[sub.model == n]
        ax.plot(s.level, s[metric], "o-", lw=2.5 if n == final_name else 1, label=n)
    ax.set_title(f"{tag}"); ax.set_xlabel("rate" if "missing" in tag else "sigma"); ax.set_ylabel("test ROC-AUC")
axes[0].legend(fontsize=7)
fs = shift[shift.model == final_name].set_index("perturbation")
axes[2].barh(fs.index, fs.recall, color="#4C78A8", label="recall")
axes[2].barh(fs.index, fs.precision, height=.4, color="#F58518", label="precision")
axes[2].axvline(ref.loc[final_name, "recall"], c="#4C78A8", ls="--")
axes[2].axvline(ref.loc[final_name, "precision"], c="#F58518", ls="--")
axes[2].set_title(f"{final_name}: distribution shift scenarios\n(dashed = clean test)", fontsize=10)
axes[2].legend(fontsize=8); axes[2].tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp5_robustness.png", dpi=130); plt.close(fig)
