# Oral defense study guide (20 % of the grade)

The instructor will pick a change, ask you to **predict** the effect, **run** it, and **explain** it.
Always answer in this order: *prediction → mechanism (why) → run → compare with prediction*.
All numbers below come from the training-set CV (validation) unless "test" is written.

---------------------------------------------------------------------------------------------------
## 1. The pipeline in one minute (memorise this)

1. Load CSV → fix `TotalCharges` text to numbers (11 blanks → NaN) → drop `customerID`.
2. **Stratified 80/20 split** (seed 42): 5,634 train / 1,409 test, both 26.5 % churn. Test is locked away.
3. Pipeline = `ColumnTransformer` [numeric: median impute → StandardScaler | SeniorCitizen: mode impute |
   15 categoricals: mode impute → one-hot] → (optional selector) → model. 19 inputs → 45 columns.
4. 5-fold stratified CV on training data for comparison, tuning (GridSearchCV, scoring ROC-AUC).
5. Out-of-fold predictions → choose the threshold that minimises cost (FP = 1, FN = 5).
6. Pick the model with lowest validation cost (Random Forest), evaluate **once** on test, save it.
7. Robustness tests on perturbed copies of the test set. Streamlit app loads the saved pipeline.

**Why the pipeline prevents leakage:** `cross_validate(pipeline, ...)` calls `fit` on 4 folds only,
so the scaler's mean/std, the imputer's median, the one-hot categories and the MI/PCA selector never
see the validation fold. If we had scaled the whole dataset first, the validation fold's statistics
would leak into training.

---------------------------------------------------------------------------------------------------
## 2. KNN from scratch — be able to write this on the board

```
fit(X, y):         store X, y  (also precompute ||x||² for speed)          ← "lazy learner"
distance:          d(q, x) = sqrt( Σ_j (q_j − x_j)² )
                   vectorised: ||q−x||² = ||q||² + ||x||² − 2·q·x   (one matrix product)
neighbours:        argpartition(D, k−1)[:, :k]  → the k smallest, then sort those k
predict_proba:     P(churn) = (# churners among the k neighbours) / k
                   (distance-weighted: weight = 1/d, exact match d=0 gets all the weight)
predict:           argmax → churn if P > 0.5 (ties → class 0, same as sklearn)
our decision:      contact if P ≥ 0.218 (cost-optimal threshold for KNN)
```

**Verification:** same preprocessed inputs, sklearn `KNeighborsClassifier(algorithm="brute")`.
Distances equal up to 1e-12, predictions agree 99.86–100 %. Every disagreement is a **tie**: the k-th
and (k+1)-th neighbours are at exactly the same distance (e.g. two customers with identical one-hot
profiles), and the two implementations break the tie differently. 11 of 11 mismatches at k=5 are ties.

**Complexity:** fit O(1) (just store), predict O(n_train × d) per query → slow at prediction time,
memory n_queries × n_train for the distance matrix (we batch 512 queries).

**Manual trace (toy example in `tests/` and `02_verify_knn.py`):** training points (1,1)→0, (2,1)→0,
(4,4)→1, (5,4)→1, (1,2)→1, query (1.5,1.5), k=3. Distances: 0.707, 0.707, 3.536, 4.301, 0.707 →
neighbours 0, 1, 4 with labels 0, 0, 1 → P(churn) = 1/3 → predict 0.

Trace a real customer: `python scripts/defense_playground.py --model knn --k 5 --trace 3 --test`
(remember: inputs are **standardised** first — tenure z = (tenure − mean)/std from the training set).

---------------------------------------------------------------------------------------------------
## 3. Likely instructor changes — predictions you should give

| Change | Predict | Why | Measured |
|---|---|---|---|
| KNN k = 1 | Train AUC ≈ 1, validation drops a lot | each point is its own neighbour (memorises noise) → **overfitting**, high variance | train 0.997, val 0.647 |
| KNN k = 101 → 501 | Small drop | too smooth, neighbourhood covers very different customers → **underfitting**, high bias | 0.838 → 0.830 |
| KNN without scaling | AUC drops ≈ 0.035 | `TotalCharges` (0–8,700) is 99.97 % of the squared distance; KNN then ignores the 42 binary columns | 0.781 → 0.746 (k=5) |
| Small k and threshold | Scores coarse | with k = 5 the score can only be 0, .2, .4, .6, .8, 1 → threshold 0.02 means "≥ 1 churner among 5" | — |
| Tree max_depth = 1 | Underfits | one split (contract type) | val ≈ 0.73 |
| Tree depth 20, leaf 1 | Train 1.00, val ≈ 0.66 | leaves contain single customers → **overfitting** | train 1.000, val 0.658 |
| Tree depth 5–6 | Best | balance | val 0.829–0.833 |
| RF without `Contract` + `tenure` | Only small drop | information is **redundant**: TotalCharges ≈ tenure×Monthly, payment method / add-ons correlate with contract | val AUC 0.848 → 0.833 |
| Drop `TotalCharges` | Almost no change | r = 1.00 with tenure×MonthlyCharges | — (try it) |
| Drop `gender` | No change | single-feature AUC 0.505 = random | — |
| Threshold 0.185 → 0.5 (RF) | Precision ↑, recall ↓, **cost ↑** | fewer contacts; each missed churner costs 5× | val recall 0.90 → 0.48, cost 0.417 → 0.745 |
| Threshold ↓ to 0.05 | Recall → 1, precision → 0.27, cost → "contact everyone" 0.735 | | |
| FN cost 5 → 1 (equal costs) | Threshold moves up to ≈ 0.5 | theory below | |
| Remove StandardScaler for trees / NB | No change | trees split on thresholds (order only); Gaussian NB models each feature separately | identical |
| SVM: large C | Overfits | small margin, fits training points | C=100: train 0.97, val 0.76 |
| LR: very small C (1e-4) | Underfits slightly | strong L2 shrinks all coefficients to ≈ 0 | 0.835 |

**Theory of the threshold (very likely question):** contact if expected cost of not contacting >
expected cost of contacting: `p · C_FN > (1 − p) · C_FP` → `p > C_FP / (C_FP + C_FN) = 1/6 ≈ 0.167`.
Our thresholds chosen empirically on validation data are 0.17 (LR) and 0.185 (RF) — close to theory.
They are not exactly 1/6 because the scores are not perfectly calibrated probabilities.

---------------------------------------------------------------------------------------------------
## 4. Questions you should be ready to answer

**Why not just maximise accuracy?** The "never contact" baseline already has 73.5 % accuracy and is
useless (it catches no churners). Errors have different costs, so we optimise expected cost.

**Why ROC-AUC for tuning but cost for the final choice?** AUC measures ranking quality independent of
the threshold, so it is stable for tuning hyperparameters; the business decision then needs a
threshold, which we choose with the cost function.

**Why Random Forest and not Logistic Regression (they are close)?** Selection rule fixed before
looking at the test set: lowest validation cost (RF 0.417 vs LR 0.423 — inside CV noise, honestly a
tie). RF was also far more robust: at 50 % missing values RF AUC 0.78 vs LR 0.66; with noise σ = 1
RF 0.82 vs LR 0.71. On the test set LR was slightly cheaper (0.427 vs 0.447), but changing the choice
after seeing the test set would be leakage. LR's advantage is interpretability (coefficients).

**Why did LR break under noise?** C = 10 is weak regularisation, and `tenure`, `MonthlyCharges` and
`TotalCharges` are almost collinear (TotalCharges ≈ tenure × Monthly). The model can use large
opposite-sign coefficients that cancel on clean data; noise breaks the cancellation.

**Does the ML model beat a simple rule?** Only modestly: "contact every month-to-month customer"
costs 0.475 per customer on test, RF 0.447 (≈ 6 % cheaper) with better precision. Be honest about it;
it is a strong domain baseline because contract type is the strongest single predictor.

**Why is the default SVM recall 0?** The tuned SVM (C = 0.1) has a decision function that is almost
always below 0 on this imbalanced data; at the default boundary it predicts nobody as churn. After
moving the threshold (−1.03) it is competitive. Lesson: a threshold must be chosen explicitly.

**Why not show probabilities in the app?** Random-forest scores are averages of leaf frequencies,
not calibrated probabilities (see calibration plot, Brier 0.136). The app shows a "risk score", the
recommended action and the empirical churn rate of test customers with a similar score.

**Feature selection result?** Mutual-information SelectKBest and PCA (inside the pipeline) never
beat all 45 columns for LR; for KNN 20 MI features gave +0.005 AUC — not worth it. With only 19
inputs and 5.6k rows the curse of dimensionality is mild.

**Imbalance handling?** Stratified split and folds, metrics that ignore the majority class (recall,
precision, F1, AUC), and cost-based threshold moving instead of resampling.

**Leakage checks?** ID dropped; no feature computed from the label; max single-feature AUC 0.74 (no
"too good" feature); preprocessing inside the pipeline; test used once. Remaining risk: the data is a
snapshot — tenure and charges are measured at the same time as churn, so a real deployment must use
features available *before* the prediction month.

**Main limitations?** Weak on long contracts (recall 0.44 for 1–2 year contracts, 0 of 9 two-year
churners caught); scores not calibrated; one fictional company / snapshot; cost ratio is assumed;
predicts who may leave, not whether an offer would change their decision.

---------------------------------------------------------------------------------------------------
## 5. Where things are in the code (for "modify and run")

| To change… | Edit / run |
|---|---|
| Cost of FN / FP | `src/config.py` → `COST_FN`, `COST_FP`, then rerun `07` |
| Test size, seed, folds | `src/config.py` |
| Scaling / imputation / encoding | `src/preprocess.py` |
| KNN logic | `src/knn_scratch.py` (`_distances`, `kneighbors`, `predict_proba`) |
| Hyperparameter grids | `scripts/06_exp_tuning.py` → `grids` |
| Quick single change | `scripts/defense_playground.py --help` |
| Print the tree's rules | `from sklearn.tree import export_text; export_text(pipe.named_steps['model'], feature_names=list(pipe.named_steps['prep'].get_feature_names_out()))` |

Practise at least: k = 1, k = 501, `--no-scale`, depth 1 and 20, dropping `Contract`, threshold 0.5,
and one manual KNN trace. Run `python -m pytest -q` to show the scratch KNN tests pass.
