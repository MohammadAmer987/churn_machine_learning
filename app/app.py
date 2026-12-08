"""Customer Churn Decision Support — Streamlit app.

Run from the project root:   streamlit run app/app.py
(requires models/final_model.joblib, created by scripts/07_threshold_and_test.py)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C

st.set_page_config(page_title="Churn Decision Support", page_icon="📉", layout="wide")


@st.cache_resource
def load_models():
    final = joblib.load(C.MODEL_DIR / "final_model.joblib")
    knn = joblib.load(C.MODEL_DIR / "knn_scratch_model.joblib")
    return final, knn


final, knn = load_models()
pipe, THR = final["pipeline"], final["threshold"]
ref_s, ref_y = np.asarray(final["reference_scores"]), np.asarray(final["reference_labels"])

OPTIONS = {
    "gender": ["Female", "Male"], "Partner": ["Yes", "No"], "Dependents": ["No", "Yes"],
    "PhoneService": ["Yes", "No"], "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["Fiber optic", "DSL", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}


def predict(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in C.CATEGORICAL_FEATURES:
        df[c] = df[c].astype(str)
    out = pd.DataFrame(index=df.index)
    out["risk_score"] = pipe.predict_proba(df[C.ALL_FEATURES])[:, 1]
    out["decision"] = np.where(out.risk_score >= THR, "CONTACT (retention offer)", "no action")
    out["knn_scratch_score"] = knn["pipeline"].predict_proba(df[C.ALL_FEATURES])[:, 1]
    return out


def observed_rate(score, width=0.05):
    m = np.abs(ref_s - score) <= width
    return (ref_y[m].mean() if m.sum() >= 15 else np.nan), int(m.sum())


# ---------------------------------------------------------------- header
st.title("📉 Customer Churn — Retention Decision Support")
st.caption(f"Model: **{final['model_name']}** · decision threshold **{THR:.3f}** "
           f"(chosen on validation data to minimise cost with FN = {final['cost_fn']:g} × FP)")

tab1, tab2, tab3 = st.tabs(["Single customer", "Batch (CSV upload)", "Model card & limitations"])

# ---------------------------------------------------------------- single
with tab1:
    c1, c2, c3 = st.columns(3)
    inp = {}
    with c1:
        st.subheader("Account")
        inp["tenure"] = st.number_input("Tenure (months)", 0, 100, 5)
        inp["Contract"] = st.selectbox("Contract", OPTIONS["Contract"])
        inp["MonthlyCharges"] = st.number_input("Monthly charges ($)", 0.0, 200.0, 85.0, step=0.5)
        auto_total = st.checkbox("Estimate total charges as tenure × monthly", value=True)
        inp["TotalCharges"] = (inp["tenure"] * inp["MonthlyCharges"] if auto_total else
                               st.number_input("Total charges ($)", 0.0, 10000.0, 425.0))
        inp["PaymentMethod"] = st.selectbox("Payment method", OPTIONS["PaymentMethod"])
        inp["PaperlessBilling"] = st.selectbox("Paperless billing", OPTIONS["PaperlessBilling"])
    with c2:
        st.subheader("Services")
        for f in ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                  "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
            inp[f] = st.selectbox(f, OPTIONS[f])
    with c3:
        st.subheader("Demographics")
        inp["gender"] = st.selectbox("Gender", OPTIONS["gender"])
        inp["SeniorCitizen"] = int(st.selectbox("Senior citizen", ["No", "Yes"]) == "Yes")
        inp["Partner"] = st.selectbox("Partner", OPTIONS["Partner"])
        inp["Dependents"] = st.selectbox("Dependents", OPTIONS["Dependents"])

    # consistency warnings (the model will still run, but the input is unusual)
    warn = []
    if inp["InternetService"] == "No" and any(inp[f] in ("Yes", "No") for f in
            ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]):
        warn.append("Internet service is 'No' but internet add-ons are not 'No internet service'.")
    if inp["PhoneService"] == "No" and inp["MultipleLines"] != "No phone service":
        warn.append("Phone service is 'No' but MultipleLines is not 'No phone service'.")
    if inp["tenure"] > 72:
        warn.append("Tenure above 72 months is outside the training data range (0–72).")
    if not 18 <= inp["MonthlyCharges"] <= 119:
        warn.append("Monthly charges are outside the training range ($18–$119); treat the result with caution.")
    for w in warn:
        st.warning(w)

    res = predict(pd.DataFrame([inp])).iloc[0]
    st.divider()
    a, b, c = st.columns(3)
    a.metric("Churn risk score", f"{res.risk_score:.2f}", help="Ranking score from the model, 0–1. Not a calibrated probability.")
    b.metric("Recommended action", res.decision.split(" (")[0])
    rate, n = observed_rate(res.risk_score)
    c.metric("Held-out customers with a similar score who churned",
             "n/a" if np.isnan(rate) else f"{rate:.0%}", help=f"Based on {n} test-set customers within ±0.05 of this score.")
    if res.risk_score >= THR:
        st.error(f"Score {res.risk_score:.2f} ≥ threshold {THR:.2f} → contact this customer with a retention offer.")
    else:
        st.success(f"Score {res.risk_score:.2f} < threshold {THR:.2f} → no action recommended.")
    st.caption(f"Second opinion — from-scratch KNN (k={knn['pipeline'].named_steps['model'].n_neighbors}): "
               f"{res.knn_scratch_score:.0%} of the most similar training customers churned "
               f"(its own threshold: {knn['threshold']:.2f}).")
    st.info("The risk score ranks customers; it is **not** a reliable probability. "
            "The tree ensemble's scores are not calibrated (see Model card), so use the action, "
            "not the exact number.")

# ---------------------------------------------------------------- batch
with tab2:
    st.write("Upload a CSV with the 19 input columns used in the IBM Telco dataset "
             "(extra columns such as customerID or Churn are ignored).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        missing = [c for c in C.ALL_FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
            out = pd.concat([df, predict(df)], axis=1).sort_values("risk_score", ascending=False)
            n_contact = (out.risk_score >= THR).sum()
            st.write(f"**{n_contact} of {len(out)}** customers recommended for contact.")
            st.dataframe(out, width="stretch")
            st.download_button("Download predictions", out.to_csv(index=False), "churn_predictions.csv")

# ---------------------------------------------------------------- model card
with tab3:
    tm = final["test_metrics"]
    st.markdown(f"""
**Intended user:** retention / customer-care team of a telecom operator.
**Decision supported:** whether to contact a customer with a retention offer this month.
**Cost assumption:** missing a churner (FN) costs {final['cost_fn']:g}× as much as an unnecessary offer (FP).

**Held-out test performance at the chosen threshold** (1,409 customers, never used for training or tuning):
recall {tm['recall']:.2f} · precision {tm['precision']:.2f} · F1 {tm['f1']:.2f} · ROC-AUC {tm['roc_auc']:.3f} ·
expected cost {tm['cost_per_customer']:.3f} per customer · Brier score {final['brier']:.3f}

**Limitations**
- The scores are **not calibrated probabilities**; they are only useful for ranking and for the threshold decision.
- Trained on one public snapshot (IBM Telco sample, ~7k customers, US). A different operator,
  country or time period may behave differently — re-validate before use.
- Weak on long-contract customers: on the test set it found only about half of the one-year-contract
  churners and none of the 9 two-year-contract churners.
- Only about 45 % of contacted customers would actually churn: the threshold intentionally accepts
  many false alarms because a missed churner is assumed to be 5× more expensive.
- The cost ratio is an assumption. If an offer is expensive, the threshold should be raised.
- It predicts *who* may leave, not *why* or whether an offer will change their mind (no causal claim).
""")
    if final.get("feature_importance") is not None:
        st.write("Global feature importance (impurity-based, top 12):")
        st.bar_chart(final["feature_importance"].head(12))
