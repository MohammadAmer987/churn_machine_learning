"""Loading, minimal cleaning and the fixed stratified train/test split.

Only *row-level, label-independent* cleaning happens here (type fixes,
dropping the ID). Anything that learns from data (imputation values,
scaling, encoding categories, feature selection) lives in the sklearn
Pipeline so it is fitted on training folds only.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw() -> pd.DataFrame:
    return pd.read_csv(C.DATA_PATH)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with correct dtypes. Does NOT impute anything."""
    df = df.copy()
    # TotalCharges is stored as text; 11 rows contain a blank string.
    # All of them have tenure == 0 (brand-new customers, never billed).
    # We turn blanks into NaN and let the pipeline's imputer handle them.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip()
                                       .replace("", np.nan), errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    for c in C.CATEGORICAL_FEATURES:
        df[c] = df[c].astype(str)
    return df


def to_xy(df: pd.DataFrame):
    X = df[C.ALL_FEATURES].copy()
    y = (df[C.TARGET] == C.POSITIVE_LABEL).astype(int).to_numpy()
    return X, y


def get_split(save: bool = True):
    """Fixed stratified 80/20 split. Saved to disk so every script and the
    report use exactly the same rows."""
    df = clean(load_raw())
    train_df, test_df = train_test_split(
        df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.RANDOM_STATE)
    if save:
        train_df[[C.ID_COL]].to_csv(C.SPLIT_DIR / "train_ids.csv", index=False)
        test_df[[C.ID_COL]].to_csv(C.SPLIT_DIR / "test_ids.csv", index=False)
    X_tr, y_tr = to_xy(train_df)
    X_te, y_te = to_xy(test_df)
    return X_tr, X_te, y_tr, y_te


def load_train():
    """Training data only — use this everywhere except the final evaluation."""
    X_tr, _, y_tr, _ = get_split(save=False)
    return X_tr, y_tr


def load_test():
    """Holdout test data — only the final-evaluation and robustness scripts call this."""
    _, X_te, _, y_te = get_split(save=False)
    return X_te, y_te
