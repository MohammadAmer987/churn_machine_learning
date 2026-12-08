"""Experiment 2 - All features vs a selected subset (mutual information,
SelectKBest) vs PCA. Selector/PCA live INSIDE the pipeline, so they are
re-fitted on each training fold (no leakage from validation folds).

Run:  python scripts/05_exp_features.py
"""
import sys
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from src import config as C
from src.data import load_train
from src.knn_scratch import KNNScratch
from src.preprocess import make_preprocessor, make_pipeline

X, y = load_train()
cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
N_ALL = make_preprocessor().fit_transform(X).shape[1]
mi = partial(mutual_info_classif, random_state=C.RANDOM_STATE)

models = {"Logistic Regression": LogisticRegression(max_iter=2000, random_state=C.RANDOM_STATE),
          "KNN (scratch, k=25)": KNNScratch(n_neighbors=25)}
ks = [2, 3, 5, 8, 10, 15, 20, 30, N_ALL]

rows = []
for mname, model in models.items():
    for k in ks:
        for method in ("SelectKBest (MI)", "PCA"):
            if k == N_ALL:
                sel, method_lbl = None, "All features"
            else:
                sel = SelectKBest(mi, k=k) if method.startswith("Select") else \
                      PCA(n_components=k, random_state=C.RANDOM_STATE)
                method_lbl = method
            r = cross_validate(make_pipeline(model, selector=sel), X, y, cv=cv,
                               scoring=["roc_auc", "f1"])
            rows.append({"model": mname, "method": method_lbl, "n_dims": k,
                         "roc_auc": r["test_roc_auc"].mean(), "roc_auc_std": r["test_roc_auc"].std(),
                         "f1": r["test_f1"].mean(), "fit_time_s": r["fit_time"].mean()})
            if k == N_ALL:
                break
        print(mname, k, "done")
res = pd.DataFrame(rows)
res.round(4).to_csv(C.TABLE_DIR / "exp2_features.csv", index=False)
print(res.round(3).to_string(index=False))

# Which features does MI pick? (fitted on the whole training set, for reporting only)
prep = make_preprocessor().fit(X)
Z = prep.transform(X)
scores = pd.Series(mi(Z, y), index=prep.get_feature_names_out()).sort_values(ascending=False)
scores.round(4).to_csv(C.TABLE_DIR / "exp2_mutual_information.csv", header=["mutual_info"])
print("\nTop 10 by mutual information:\n", scores.head(10).round(4))

pca = PCA(random_state=C.RANDOM_STATE).fit(Z)
cum = pca.explained_variance_ratio_.cumsum()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, mname in zip(axes[:2], models):
    sub = res[res.model == mname]
    allv = sub[sub.method == "All features"].roc_auc.iloc[0]
    for method, col in (("SelectKBest (MI)", "#4C78A8"), ("PCA", "#F58518")):
        s = sub[sub.method == method]
        ax.plot(s.n_dims, s.roc_auc, "o-", color=col, label=method)
    ax.axhline(allv, ls="--", c="k", label=f"All {N_ALL} features ({allv:.3f})")
    ax.set_xlabel("number of features / components"); ax.set_ylabel("CV ROC-AUC")
    ax.set_title(mname); ax.legend(fontsize=8)
axes[2].plot(range(1, len(cum) + 1), cum, "o-", ms=3)
axes[2].axhline(.9, ls=":", c="grey"); axes[2].set_title("PCA cumulative explained variance")
axes[2].set_xlabel("components")
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp2_features.png", dpi=130); plt.close(fig)
