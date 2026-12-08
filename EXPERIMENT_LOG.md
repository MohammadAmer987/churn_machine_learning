# Experiment log

All runs use RANDOM_STATE = 42 and 5-fold stratified CV on the 5,634-row training set unless stated.
"Unsuccessful" trials are kept on purpose — they explain later decisions.

| # | Date | Script / setting | Result | Status / decision |
|---|---|---|---|---|
| 1 | 2026-12-09 | EDA | 11 blank `TotalCharges` (all tenure = 0); 26.5 % churn; no IQR outliers; max single-feature AUC 0.74 | Treat blanks as missing → median imputation in pipeline; stratify split; no leakage found |
| 2 | 2026-12-09 | `TotalCharges` vs `tenure × MonthlyCharges` | r = 1.00 | Kept (redundant, not leakage); noted as collinearity risk for LR |
| 3 | 2026-12-09 | Scratch KNN vs sklearn (16 settings) | distances equal to 1e-12, prediction agreement 99.86–100 % | Differences fully explained by distance ties (11/11 for k=5) — accepted |
| 4 | 2026-12-09 | First Manhattan implementation (3-D broadcast of 512 queries) | ≈ 780 MB temporary array | **Unsuccessful** (memory) → process 32 queries at a time |
| 5 | 2026-12-09 | `SVC(probability=True)` | deprecated in scikit-learn 1.9 | **Changed**: SVM scored with `decision_function`; thresholds searched on score quantiles |
| 6 | 2026-12-09 | Default models (exp 0) | LR best AUC 0.846; unpruned tree 0.654 (train 1.00) | Tree clearly overfits → tune depth |
| 7 | 2026-12-09 | Raw vs scaled (exp 1) | KNN AUC 0.746 → 0.781; SVM F1 0.00 → 0.58; LR/tree/NB unchanged; raw LR hit lbfgs iteration limit | Always scale numeric features |
| 8 | 2026-12-09 | SelectKBest(MI) / PCA (exp 2) | Best subset ≈ all features for LR; KNN +0.005 AUC with 20 MI features | **No gain worth the complexity** → keep all 19 features |
| 9 | 2026-12-09 | Validation curves (exp 3) | KNN best k ≈ 101; tree best depth 5–6; SVM overfits for C ≥ 1 | Grid search ranges centred on these |
| 10 | 2026-12-09 | Grid search (exp 3), 187 configs total, ~10 min | RF 0.8485, LR 0.8463, SVM 0.8381, KNN 0.8377, tree 0.8329, NB 0.8294 | Tuned params → `models/best_params.json` |
| 11 | 2026-12-09 | SVM tuned C=0.1 at default boundary (0) | predicts nobody as churn (recall 0) | **Failure at default threshold** → shows why threshold must be chosen explicitly |
| 12 | 2026-12-09 | Cost-based thresholds on OOF predictions (exp 4) | RF lowest validation cost 0.417 (thr 0.185); LR 0.423 | Final model = RF (rule fixed in advance: lowest validation cost) |
| 13 | 2026-12-09 | FINAL test evaluation (once) | RF cost 0.447, recall 0.88, precision 0.45, AUC 0.845; LR had slightly lower test cost (0.427) | Kept RF — switching after seeing test results would be test-set leakage |
| 14 | 2026-12-09 | Robustness (exp 5) | RF most robust; LR AUC drops to 0.66 at 50 % missing and 0.71 with σ = 1 noise | Confirms RF choice; LR's large C + collinear charges make it fragile |
| 15 | 2026-12-09 | Distribution shift | 1–2 year contracts: recall 0.44, precision 0.25 | **Documented failure case** → limitation in app & report |
| 16 | 2026-12-09 | Full clean rerun via `run_all.py` | identical tables | Reproducibility confirmed |

## Ideas tried mentally but not run (time budget) — candidates for future work
* `class_weight="balanced"` instead of threshold moving (expected similar effect on ranking).
* Probability calibration (`CalibratedClassifierCV`) so the app can show real probabilities.
* Gradient boosting (not in the allowed model list for the comparison).
