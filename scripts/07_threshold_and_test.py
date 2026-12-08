"""Experiment 4 - Metrics, cost-based threshold choice and FINAL test evaluation.

1. Out-of-fold (OOF) scores on the training set = validation data.
2. For each tuned model choose the threshold that minimises expected cost
   (FP = 1, FN = 5) on those validation scores.
3. Select the final model using validation cost (NOT the test set).
4. Only now: fit every tuned model on the full training set and evaluate
   once on the untouched test set (at 0.5 and at the chosen threshold).
5. Calibration check and error analysis of the final model on the test set.
6. Save the final pipeline + threshold for the application.

Run:  python scripts/07_threshold_and_test.py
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
from sklearn.calibration import calibration_curve
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (ConfusionMatrixDisplay, brier_score_loss,
                             confusion_matrix, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import config as C
from src.data import load_test, load_train
from src.models import (base_models, baselines, best_threshold, metric_row,
                        scores_of)
from src.preprocess import make_pipeline

warnings.filterwarnings("ignore", category=ConvergenceWarning)
X, y = load_train()
cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
best_params = json.loads((C.MODEL_DIR / "best_params.json").read_text())


def tuned(name):
    return make_pipeline(base_models()[name].set_params(**best_params[name]))


names = list(best_params)
method = lambda n: "decision_function" if n.startswith("SVM") else "predict_proba"

# ---------------------------------------------------------------- 1-3 validation
val_rows, oof, thr = [], {}, {}
for n in names:
    s = cross_val_predict(tuned(n), X, y, cv=cv, method=method(n))
    s = s[:, 1] if s.ndim == 2 else s
    oof[n] = s
    t, c, costs, grid = best_threshold(y, s)
    thr[n] = t
    default_t = 0.0 if n.startswith("SVM") else 0.5   # SVM's natural boundary is 0
    r05 = metric_row(y, s, default_t)
    rt = metric_row(y, s, t)
    val_rows.append({"model": n, "default_threshold": default_t, "chosen_threshold": round(t, 4),
                     "roc_auc": r05["roc_auc"],
                     "f1@default": r05["f1"], "recall@default": r05["recall"],
                     "precision@default": r05["precision"], "cost@default": r05["cost_per_customer"],
                     "f1@chosen": rt["f1"], "recall@chosen": rt["recall"],
                     "precision@chosen": rt["precision"], "cost@chosen": rt["cost_per_customer"]})
    print(f"{n:20s} OOF AUC={r05['roc_auc']:.3f}  thr={t:.3f}  cost {r05['cost_per_customer']:.3f} -> {rt['cost_per_customer']:.3f}")

# baselines on validation, for reference
for n, b in baselines().items():
    est = b if "rule" in n else make_pipeline(b)
    s = cross_val_predict(est, X, y, cv=cv, method="predict_proba")[:, 1]
    r = metric_row(y, s, 0.5)
    val_rows.append({"model": n, "default_threshold": .5, "chosen_threshold": .5,
                     "roc_auc": r["roc_auc"], "f1@default": r["f1"], "recall@default": r["recall"],
                     "precision@default": r["precision"], "cost@default": r["cost_per_customer"],
                     "f1@chosen": r["f1"], "recall@chosen": r["recall"],
                     "precision@chosen": r["precision"], "cost@chosen": r["cost_per_customer"]})
# "contact everybody" is also a valid policy for the business
everyone = metric_row(y, np.ones_like(y, dtype=float), 0.5)
val_rows.append({"model": "Baseline: contact everyone", "default_threshold": 0, "chosen_threshold": 0,
                 "roc_auc": .5, "f1@default": everyone["f1"], "recall@default": 1.0,
                 "precision@default": everyone["precision"], "cost@default": everyone["cost_per_customer"],
                 "f1@chosen": everyone["f1"], "recall@chosen": 1.0,
                 "precision@chosen": everyone["precision"], "cost@chosen": everyone["cost_per_customer"]})
val = pd.DataFrame(val_rows)
val.round(4).to_csv(C.TABLE_DIR / "exp4_validation_thresholds.csv", index=False)

ml = val[val.model.isin(names)]
FINAL = ml.sort_values(["cost@chosen", "roc_auc"], ascending=[True, False]).iloc[0]["model"]
print(f"\nSelected on VALIDATION cost: {FINAL} (threshold {thr[FINAL]:.3f})")

# cost-vs-threshold plot for the probabilistic models
fig, ax = plt.subplots(figsize=(7, 4))
for n in names:
    if n.startswith("SVM"):
        continue
    grid = np.linspace(.02, .98, 97)
    costs = [metric_row(y, oof[n], t)["cost_per_customer"] for t in grid]
    ax.plot(grid, costs, label=n, lw=2.5 if n == FINAL else 1)
ax.axvline(.5, ls=":", c="grey"); ax.axvline(thr[FINAL], ls="--", c="k", label=f"chosen ({thr[FINAL]:.2f})")
ax.set_xlabel("decision threshold"); ax.set_ylabel("expected cost per customer (validation)")
ax.set_title(f"Cost of errors vs threshold (FP={C.COST_FP:g}, FN={C.COST_FN:g})"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp4_cost_vs_threshold.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 4 TEST (once)
X_te, y_te = load_test()
test_rows, fitted, test_scores = [], {}, {}
for n in names:
    m = tuned(n).fit(X, y)
    fitted[n] = m
    s = scores_of(m, X_te) if not n.startswith("SVM") else m.decision_function(X_te)
    test_scores[n] = s
    d = 0.0 if n.startswith("SVM") else 0.5
    for label, t in (("default", d), ("chosen", thr[n])):
        test_rows.append({"model": n, "threshold_type": label, "threshold": round(t, 4),
                          **metric_row(y_te, s, t)})
for n, b in baselines().items():
    est = (b if "rule" in n else make_pipeline(b)).fit(X, y)
    s = est.predict_proba(X_te)[:, 1]
    test_rows.append({"model": n, "threshold_type": "default", "threshold": .5, **metric_row(y_te, s, .5)})
test_rows.append({"model": "Baseline: contact everyone", "threshold_type": "default", "threshold": 0,
                  **metric_row(y_te, np.ones(len(y_te)), .5)})
test = pd.DataFrame(test_rows)
test.round(4).to_csv(C.TABLE_DIR / "exp4_test_results.csv", index=False)
pd.set_option("display.width", 220)
print(test[["model", "threshold_type", "threshold", "accuracy", "precision", "recall", "f1",
            "roc_auc", "cost_per_customer", "TN", "FP", "FN", "TP"]].round(3).to_string(index=False))

# ROC curves + confusion matrices
fig, ax = plt.subplots(figsize=(6, 5))
for n in names:
    fpr, tpr, _ = roc_curve(y_te, test_scores[n])
    auc = test[(test.model == n) & (test.threshold_type == "default")].roc_auc.iloc[0]
    ax.plot(fpr, tpr, lw=2.5 if n == FINAL else 1, label=f"{n} ({auc:.3f})")
ax.plot([0, 1], [0, 1], "k:"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves on the held-out test set"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp4_roc_test.png", dpi=130); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for ax, n in zip(axes.ravel(), names + [FINAL]):
    is_last = ax is axes.ravel()[-1]
    t = thr[n] if is_last else (0.0 if n.startswith("SVM") else .5)
    cm = confusion_matrix(y_te, (test_scores[n] >= t).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["stay", "churn"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"{n}\nthreshold {t:.2f}" + ("  (FINAL, cost-tuned)" if is_last else ""), fontsize=9)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp4_confusion_matrices.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 5 calibration + errors
final = fitted[FINAL]
p_te = scores_of(final, X_te)
fig, ax = plt.subplots(figsize=(5, 4.5))
frac, mean_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
ax.plot(mean_pred, frac, "o-", label=FINAL); ax.plot([0, 1], [0, 1], "k:", label="perfect")
ax.set_xlabel("predicted score"); ax.set_ylabel("observed churn rate")
brier = brier_score_loss(y_te, p_te)
ax.set_title(f"Calibration on test set (Brier = {brier:.3f})"); ax.legend()
fig.tight_layout(); fig.savefig(C.FIG_DIR / "exp4_calibration.png", dpi=130); plt.close(fig)

pred = (p_te >= thr[FINAL]).astype(int)
err = X_te.copy()
err["true"], err["score"], err["pred"] = y_te, p_te, pred
err["outcome"] = np.select([(pred == 1) & (y_te == 1), (pred == 0) & (y_te == 0),
                            (pred == 1) & (y_te == 0)], ["TP", "TN", "FP"], "FN")
prof = err.groupby("outcome").agg(n=("true", "size"), tenure_mean=("tenure", "mean"),
                                  monthly_mean=("MonthlyCharges", "mean"),
                                  pct_month_to_month=("Contract", lambda s: (s == "Month-to-month").mean()),
                                  pct_fiber=("InternetService", lambda s: (s == "Fiber optic").mean()),
                                  score_mean=("score", "mean"))
prof.round(3).to_csv(C.TABLE_DIR / "exp4_error_profile.csv")
print("\nError profile of final model on test:\n", prof.round(3))
worst_fn = err[err.outcome == "FN"].sort_values("score").head(5)
worst_fp = err[err.outcome == "FP"].sort_values("score", ascending=False).head(5)
pd.concat([worst_fn, worst_fp]).to_csv(C.TABLE_DIR / "exp4_most_confident_errors.csv", index=False)

# churners missed per contract type
miss = err[err.true == 1].groupby("Contract").agg(churners=("true", "size"),
                                                  caught=("pred", "sum"))
miss["recall"] = miss.caught / miss.churners
miss.round(3).to_csv(C.TABLE_DIR / "exp4_recall_by_contract.csv")
print("\nRecall by contract type:\n", miss.round(3))

# ---------------------------------------------------------------- 6 save
joblib.dump({"pipeline": final, "threshold": thr[FINAL], "model_name": FINAL,
             "params": best_params[FINAL], "cost_fp": C.COST_FP, "cost_fn": C.COST_FN,
             "test_metrics": test[(test.model == FINAL) & (test.threshold_type == "chosen")].iloc[0].to_dict(),
             "brier": brier,
             # used by the app to say "of held-out customers with a similar score,
             # X % actually churned" (an empirical rate, not a calibrated probability)
             "reference_scores": p_te, "reference_labels": y_te,
             "feature_importance": pd.Series(final.named_steps["model"].feature_importances_,
                                             index=final.named_steps["prep"].get_feature_names_out())
                                     .sort_values(ascending=False)
                                     if hasattr(final.named_steps["model"], "feature_importances_") else None},
            C.MODEL_DIR / "final_model.joblib")
# also keep the scratch KNN for the app's comparison panel
joblib.dump({"pipeline": fitted["KNN (scratch)"], "threshold": thr["KNN (scratch)"]},
            C.MODEL_DIR / "knn_scratch_model.joblib")
(C.MODEL_DIR / "final_model_card.json").write_text(json.dumps(
    {"model": FINAL, "threshold": thr[FINAL], "params": best_params[FINAL], "brier_test": brier},
    indent=2, default=str))
print("saved models/final_model.joblib")
