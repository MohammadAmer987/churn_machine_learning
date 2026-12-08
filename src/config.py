"""Central configuration: paths, seeds and the business cost model.

Every script imports from here so that one change (e.g. the cost of a
false negative) propagates through the whole project.
"""
import warnings
from pathlib import Path

from sklearn.exceptions import UndefinedMetricWarning

# The majority-class baseline never predicts churn, so precision is 0/0.
# sklearn warns every fold; we already report it as 0, so silence it.
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
MODEL_DIR = ROOT / "models"
SPLIT_DIR = ROOT / "data" / "splits"

for d in (RESULTS_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR, SPLIT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- Reproducibility -------------------------------------------------------
RANDOM_STATE = 42          # used for the split, CV folds and every model
TEST_SIZE = 0.20           # 20 % stratified holdout, never touched until final eval
CV_FOLDS = 5               # stratified K-fold on the training set only

# ---- Problem definition ----------------------------------------------------
TARGET = "Churn"
ID_COL = "customerID"
POSITIVE_LABEL = "Yes"     # churn = 1

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_FEATURES = ["SeniorCitizen"]  # already 0/1
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# ---- Cost of errors (assumption, documented in the report) -----------------
# Decision: should the retention team contact this customer with an offer?
#   False negative (miss a churner)  -> lose the customer: ~ 5 months of revenue
#   False positive (offer to a stayer) -> wasted retention incentive + call time
# Expressed in "retention-offer units": FP = 1, FN = 5.
COST_FP = 1.0
COST_FN = 5.0
