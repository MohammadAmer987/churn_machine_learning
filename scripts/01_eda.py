"""Step 1 - Data understanding: missing values, duplicates, outliers,
class imbalance and leakage checks. Creates and saves the fixed split.

Run:  python scripts/01_eda.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.data import clean, get_split, load_raw

raw = load_raw()
df = clean(raw)
out = []

out.append(f"Rows: {len(df)}, columns: {df.shape[1]} "
           f"(1 ID, {len(C.ALL_FEATURES)} input features, 1 target)")

# ---- Missing values ---------------------------------------------------------
blank_tc = (raw["TotalCharges"].astype(str).str.strip() == "").sum()
out.append(f"Blank TotalCharges strings: {blank_tc}")
out.append(f"Tenure of those rows: {sorted(df.loc[df.TotalCharges.isna(), 'tenure'].unique())}")
out.append(f"Other NaNs: {int(df.drop(columns='TotalCharges').isna().sum().sum())}")

# ---- Duplicates ---------------------------------------------------------------
out.append(f"Duplicate customerIDs: {df[C.ID_COL].duplicated().sum()}")
out.append(f"Identical feature+label rows (different customers): "
           f"{df.drop(columns=C.ID_COL).duplicated().sum()}  -> kept (distinct customers)")

# ---- Class balance ----------------------------------------------------------
vc = df[C.TARGET].value_counts()
out.append(f"Class balance: {vc.to_dict()}  churn rate = {vc['Yes']/len(df):.3f}")

# ---- Outliers (IQR rule) -----------------------------------------------------
for c in C.NUMERIC_FEATURES:
    q1, q3 = df[c].quantile([.25, .75])
    iqr = q3 - q1
    n_out = ((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()
    out.append(f"IQR outliers in {c}: {n_out}  (range {df[c].min()} .. {df[c].max()})")

# ---- Leakage / redundancy checks ---------------------------------------------
ok = df.dropna()
approx = ok.tenure * ok.MonthlyCharges
corr = np.corrcoef(approx, ok.TotalCharges)[0, 1]
out.append(f"corr(TotalCharges, tenure*MonthlyCharges) = {corr:.3f} -> TotalCharges is "
           f"(almost) derived from two other features: redundant, not leakage")
num_corr = ok[C.NUMERIC_FEATURES].corr().round(3)
out.append("Numeric correlations:\n" + num_corr.to_string())

# single-feature 'too good to be true' check: if any single feature alone
# separates the classes almost perfectly, it is suspicious (possible leakage)
from sklearn.metrics import roc_auc_score
y = (df[C.TARGET] == "Yes").astype(int)
single = {}
for c in C.NUMERIC_FEATURES + C.BINARY_FEATURES:
    s = df[c].fillna(0)
    a = roc_auc_score(y, s)
    single[c] = max(a, 1 - a)
for c in C.CATEGORICAL_FEATURES:
    rate = df.groupby(c)[C.TARGET].apply(lambda s: (s == "Yes").mean())
    single[c] = roc_auc_score(y, df[c].map(rate))
single = pd.Series(single).sort_values(ascending=False)
single.round(3).to_csv(C.TABLE_DIR / "eda_single_feature_auc.csv", header=["auc"])
out.append("Single-feature AUC (in-sample, for leakage screening only):\n" + single.round(3).to_string())

# churn rate by category (for the report)
rates = []
for c in C.CATEGORICAL_FEATURES + C.BINARY_FEATURES:
    g = df.groupby(c)[C.TARGET].agg(n="size", churn_rate=lambda s: (s == "Yes").mean())
    g.index = [f"{c} = {i}" for i in g.index]
    rates.append(g)
pd.concat(rates).round(3).to_csv(C.TABLE_DIR / "eda_churn_rate_by_category.csv")

# ---- Split -------------------------------------------------------------------
X_tr, X_te, y_tr, y_te = get_split(save=True)
out.append(f"Train: {len(y_tr)} rows, churn rate {y_tr.mean():.3f} | "
           f"Test: {len(y_te)} rows, churn rate {y_te.mean():.3f}")

# ---- Figures -----------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, c in zip(axes, C.NUMERIC_FEATURES):
    for lab, col in (("No", "#4C78A8"), ("Yes", "#E45756")):
        ax.hist(df.loc[df[C.TARGET] == lab, c].dropna(), bins=30, alpha=.6,
                color=col, label=f"Churn={lab}", density=True)
    ax.set_title(c); ax.legend(fontsize=8)
fig.suptitle("Numeric feature distributions by churn status")
fig.tight_layout(); fig.savefig(C.FIG_DIR / "eda_numeric_hist.png", dpi=130); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, c in zip(axes, ["Contract", "InternetService", "PaymentMethod"]):
    r = df.groupby(c)[C.TARGET].apply(lambda s: (s == "Yes").mean()).sort_values()
    ax.barh(r.index, r.values, color="#4C78A8"); ax.set_xlim(0, .6)
    ax.set_title(f"Churn rate by {c}")
    for i, v in enumerate(r.values):
        ax.text(v + .01, i, f"{v:.0%}", va="center", fontsize=8)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "eda_churn_by_category.png", dpi=130); plt.close(fig)

text = "\n".join(out)
print(text)
(C.RESULTS_DIR / "eda_summary.txt").write_text(text)
