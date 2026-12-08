"""Preprocessing pipeline (fitted on training folds only).

numeric  -> median imputation -> (optional) StandardScaler
binary   -> most-frequent imputation (passed through as 0/1)
category -> most-frequent imputation -> one-hot encoding
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

from . import config as C


def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    else:
        num_steps.append(("identity", FunctionTransformer(feature_names_out="one-to-one")))

    numeric = Pipeline(num_steps)
    binary = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # handle_unknown='ignore' -> an unseen category becomes all-zeros
        # instead of crashing (matters for the app and robustness tests)
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, C.NUMERIC_FEATURES),
         ("bin", binary, C.BINARY_FEATURES),
         ("cat", categorical, C.CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False,
    )


def make_pipeline(model, scale: bool = True, selector=None) -> Pipeline:
    steps = [("prep", make_preprocessor(scale))]
    if selector is not None:
        steps.append(("select", selector))
    steps.append(("model", model))
    return Pipeline(steps)
