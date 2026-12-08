# Customer Churn Decision Support System

Semester project — Data Mining & Machine Learning, An-Najah National University (Computer Engineering).

**Decision supported:** each month, should the retention team contact a customer with a retention offer?
**Intended user:** retention / customer-care staff of a telecom operator.
**Cost of errors (assumption):** missing a churner (FN) = 5 units, an unnecessary offer (FP) = 1 unit.

## Results at a glance (held-out test set, 1,409 customers)

| Model | Threshold | Recall | Precision | F1 | ROC-AUC | Cost / customer |
|---|---|---|---|---|---|---|
| Baseline: never contact | – | 0.00 | – | 0.00 | 0.50 | 1.327 |
| Baseline: contact everyone | – | 1.00 | 0.27 | 0.42 | 0.50 | 0.735 |
| Baseline: contact all month-to-month | – | 0.88 | 0.43 | 0.57 | 0.73 | 0.475 |
| KNN from scratch (k=101) | 0.22 | 0.89 | 0.43 | 0.58 | 0.830 | 0.456 |
| **Random Forest (final, chosen on validation)** | **0.18** | **0.88** | **0.45** | **0.59** | **0.845** | **0.447** |

Full tables: `results/tables/`, figures: `results/figures/`, report: see the technical report.

## Project structure

```
data/                 Telco-Customer-Churn.csv (unmodified), data_dictionary.md, splits/ (train/test IDs)
src/
  config.py           paths, RANDOM_STATE=42, feature lists, cost model
  data.py             loading, type cleaning, fixed stratified 80/20 split
  preprocess.py       ColumnTransformer: impute -> scale / one-hot (fitted on training folds only)
  knn_scratch.py      KNN implemented with NumPy (fit / kneighbors / predict_proba / predict)
  models.py           model zoo, baselines, metrics, cost-based threshold search
scripts/
  01_eda.py                    data understanding, leakage checks, creates the split
  02_verify_knn.py             scratch KNN vs sklearn on identical inputs
  03_compare_models.py         6 classifiers (+ sklearn KNN) vs 2 baselines, 5-fold CV
  04_exp_scaling.py            Experiment 1: raw vs scaled
  05_exp_features.py           Experiment 2: all features vs SelectKBest(MI) vs PCA
  06_exp_tuning.py             Experiment 3: validation curves, grid search, learning curves
  07_threshold_and_test.py     Experiment 4: thresholds by cost, FINAL test evaluation, saves model
  08_exp_robustness.py         Experiment 5: missing values, noise, distribution shift
  defense_playground.py        change K / depth / features / threshold from the command line
app/app.py            Streamlit application
tests/                unit tests for the scratch KNN
results/              tables (.csv), figures (.png), eda_summary.txt, knn_verification.txt
models/               final_model.joblib, knn_scratch_model.joblib, best_params.json
EXPERIMENT_LOG.md     every run, including unsuccessful trials
DEFENSE_GUIDE.md      study guide for the oral defense
CONTRIBUTIONS.md      individual contribution statement + AI-use disclosure
```

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q          # 3 tests for the scratch KNN
python run_all.py            # all experiments, ~12-15 min (grid search is the slow part)
streamlit run app/app.py     # open http://localhost:8501
```

All randomness uses `RANDOM_STATE = 42` (split, CV folds, models, mutual information, PCA, noise),
so a rerun gives identical numbers on the same library versions.

## Leakage prevention (summary)

* The 20 % test set is split off first (stratified) and only `07_threshold_and_test.py` and
  `08_exp_robustness.py` read it, after all choices were made.
* Imputation, scaling, one-hot encoding, feature selection and PCA are steps inside one sklearn
  `Pipeline`, so in cross-validation they are re-fitted on each training fold only.
* The decision threshold and the final model are chosen on out-of-fold (validation) predictions.
* `customerID` is dropped; no feature is computed from the label.

## Quick defense commands

```bash
python scripts/defense_playground.py --model knn --k 1            # overfitting
python scripts/defense_playground.py --model knn --k 101 --no-scale
python scripts/defense_playground.py --model tree --depth 2       # underfitting
python scripts/defense_playground.py --model rf --drop Contract tenure
python scripts/defense_playground.py --model rf --threshold 0.5 --test
python scripts/defense_playground.py --model knn --k 5 --trace 3 --test   # trace one prediction
```
