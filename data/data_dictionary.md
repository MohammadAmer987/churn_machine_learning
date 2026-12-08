# Data dictionary — IBM Telco Customer Churn

**Source:** IBM sample data set "Telco Customer Churn", stable copy at
<https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv>
(also distributed on Kaggle as `blastchar/telco-customer-churn`).
A fictional but realistic telecom company in California; 7,043 customers, one row per customer,
snapshot at the end of a quarter. The file in this folder is an unmodified copy.

**Target:** `Churn` — Yes = the customer left within the last month (1,869 = 26.5 %), No = stayed (5,174).

| Column | Type | Values / range | Notes |
|---|---|---|---|
| customerID | id | unique string | **Dropped** — identifier, no predictive meaning (would allow memorisation) |
| gender | categorical | Female, Male | |
| SeniorCitizen | binary | 0, 1 | already encoded as 0/1 |
| Partner | categorical | Yes, No | has a partner |
| Dependents | categorical | Yes, No | has dependents |
| tenure | numeric | 0 – 72 months | months with the company |
| PhoneService | categorical | Yes, No | |
| MultipleLines | categorical | Yes, No, No phone service | |
| InternetService | categorical | DSL, Fiber optic, No | |
| OnlineSecurity | categorical | Yes, No, No internet service | add-on |
| OnlineBackup | categorical | Yes, No, No internet service | add-on |
| DeviceProtection | categorical | Yes, No, No internet service | add-on |
| TechSupport | categorical | Yes, No, No internet service | add-on |
| StreamingTV | categorical | Yes, No, No internet service | add-on |
| StreamingMovies | categorical | Yes, No, No internet service | add-on |
| Contract | categorical | Month-to-month, One year, Two year | |
| PaperlessBilling | categorical | Yes, No | |
| PaymentMethod | categorical | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) | |
| MonthlyCharges | numeric | 18.25 – 118.75 $ | current monthly bill |
| TotalCharges | numeric (stored as text) | 18.8 – 8,684.8 $ | 11 blank values, all with tenure = 0 → NaN, imputed (median) inside the pipeline; ≈ tenure × MonthlyCharges (r = 1.00) |
| Churn | target | Yes, No | |

**Input features used:** 19 (3 numeric, 1 binary, 15 categorical) → 45 columns after one-hot encoding.

**Data quality findings** (`scripts/01_eda.py`, `results/eda_summary.txt`): no duplicate IDs; 22 rows
share identical features+label with another row but are different customers (kept); no IQR outliers
in the numeric columns; no single feature predicts churn suspiciously well (max single-feature AUC
0.74 for tenure), so no obvious target leakage.
