from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATASET_PATH = BASE_DIR / "dataset" / "creditcard.csv"

MODEL_PATH = MODEL_DIR / "final_fraud_model.pkl"
SCALER_PATH = MODEL_DIR / "final_scaler.pkl"
THRESHOLD_PATH = MODEL_DIR / "final_threshold.pkl"

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    """Load the trained XGBoost model, StandardScaler, and decision threshold."""
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))
    return model, scaler, threshold


@st.cache_data
def load_sample_pools():
    """Load legitimate and fraudulent transaction pools from the Kaggle dataset."""
    if not DATASET_PATH.exists():
        return None, None
    df = pd.read_csv(DATASET_PATH)
    legit_df = df[df["Class"] == 0].reset_index(drop=True)
    fraud_df = df[df["Class"] == 1].reset_index(drop=True)
    return legit_df, fraud_df


def validate_features(df: pd.DataFrame) -> list[str]:
    """Return any required feature columns missing from the dataframe."""
    return [col for col in FEATURE_COLUMNS if col not in df.columns]


def run_inference(df: pd.DataFrame, model, scaler, threshold: float) -> pd.DataFrame:
    """Scale Time/Amount, run XGBoost inference, and return formatted predictions."""
    features_df = df.drop(columns=["Class"], errors="ignore")[FEATURE_COLUMNS].copy()
    features_df[["Time", "Amount"]] = scaler.transform(features_df[["Time", "Amount"]])

    probabilities = model.predict_proba(features_df)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results_df = df.drop(columns=["Class"], errors="ignore").copy()
    results_df["Fraud Probability (%)"] = np.round(probabilities * 100, 2)
    results_df["Prediction"] = np.where(
        predictions == 1, "Potential Fraud", "Legitimate"
    )
    results_df["_raw_prob"] = probabilities
    results_df["_raw_pred"] = predictions
    return results_df


def render_single_prediction(
    sample_row: pd.DataFrame,
    result_df: pd.DataFrame,
    threshold: float,
):
    """Display model prediction for a single sample independently of its known label."""
    actual_class = (
        int(sample_row["Class"].iloc[0]) if "Class" in sample_row.columns else None
    )
    fraud_prob = float(result_df["_raw_prob"].iloc[0])
    prediction = int(result_df["_raw_pred"].iloc[0])

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Fraud Probability", f"{fraud_prob * 100:.2f}%")
    with col2:
        st.metric("Decision Threshold", f"{threshold * 100:.2f}%")
    with col3:
        st.metric(
            "Model Prediction",
            "Potential Fraud (1)" if prediction == 1 else "Legitimate (0)",
        )

    st.progress(float(np.clip(fraud_prob, 0.0, 1.0)))

    if prediction == 1:
        st.error("Potential Fraudulent Transaction Detected")
    else:
        st.success("Transaction Classified as Legitimate")

    if actual_class is not None:
        actual_label = "Fraudulent (1)" if actual_class == 1 else "Legitimate (0)"
        match_text = (
            "Matches model prediction"
            if prediction == actual_class
            else "Differs from model prediction"
        )
        st.info(
            f"Dataset Ground Truth (for comparison only): **{actual_label}** — {match_text}."
        )

    with st.expander("View transaction features"):
        st.dataframe(sample_row.drop(columns=["Class"], errors="ignore"), width="stretch")


model, scaler, threshold = load_artifacts()

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

st.title("Credit Card Fraud Detection")
st.write(
    "Analyze bulk credit card transactions from a CSV file or test individual "
    "legitimate and fraudulent samples from the dataset."
)

# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------
st.divider()
st.subheader("Dashboard Overview")

history = st.session_state["prediction_history"]
total_predictions = len(history)
fraud_predictions = sum(
    item["Prediction"] == "Potential Fraud" for item in history
)
legitimate_predictions = total_predictions - fraud_predictions

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Predictions Made", total_predictions)
with col2:
    st.metric("Potential Fraud", fraud_predictions)
with col3:
    st.metric("Legitimate", legitimate_predictions)

if history:
    history_df = pd.DataFrame(history)
    st.markdown("### Prediction Distribution")
    distribution = (
        history_df["Prediction"]
        .value_counts()
        .reindex(["Legitimate", "Potential Fraud"], fill_value=0)
    )
    st.bar_chart(distribution)
else:
    st.info(
        "No predictions yet. Upload a transaction CSV or "
        "test a sample transaction to populate the dashboard."
    )

st.divider()

# --------------------------------------------------
# PREDICTION WORKFLOWS
# --------------------------------------------------
tab_csv, tab_samples = st.tabs(["Upload Transaction CSV", "Try Sample Transactions"])

with tab_csv:
    st.subheader("Bulk Transaction Analysis")
    st.caption(
        "Required columns: Time, V1–V28, Amount. If a Class column is present, "
        "it is removed before prediction to prevent target leakage."
    )

    uploaded_file = st.file_uploader(
        "Upload a CSV file containing transaction features",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read the uploaded CSV file: {exc}")
            uploaded_df = None

        if uploaded_df is not None:
            missing_cols = validate_features(uploaded_df)
            if missing_cols:
                st.error(
                    "Uploaded CSV is missing required feature columns: "
                    + ", ".join(missing_cols)
                )
            elif uploaded_df.empty:
                st.warning("The uploaded CSV file contains no rows.")
            else:
                st.success(f"Loaded {len(uploaded_df):,} transactions.")
                with st.expander("Preview uploaded transactions"):
                    st.dataframe(uploaded_df.head(20), width="stretch")

                if st.button("Analyse All Transactions", type="primary"):
                    results = run_inference(uploaded_df, model, scaler, threshold)
                    st.session_state["batch_results"] = results

                    history_records = results[
                        ["Fraud Probability (%)", "Prediction"]
                    ].to_dict("records")
                    for record in history_records:
                        st.session_state["prediction_history"].append(record)
                    st.rerun()

    if "batch_results" in st.session_state:
        results_display = st.session_state["batch_results"].drop(
            columns=["_raw_prob", "_raw_pred"], errors="ignore"
        )
        fraud_count = int((results_display["Prediction"] == "Potential Fraud").sum())
        legit_count = len(results_display) - fraud_count

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Batch Transactions", f"{len(results_display):,}")
        with m2:
            st.metric("Batch Potential Fraud", f"{fraud_count:,}")
        with m3:
            st.metric("Batch Legitimate", f"{legit_count:,}")

        st.dataframe(results_display, width="stretch")

        csv_bytes = results_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=csv_bytes,
            file_name="fraud_predictions.csv",
            mime="text/csv",
        )

with tab_samples:
    st.subheader("Try Sample Transactions")
    st.caption(
        "Select a real transaction from the Kaggle dataset. The model predicts "
        "independently of the Class label, which is revealed afterward for comparison."
    )

    legit_pool, fraud_pool = load_sample_pools()
    if legit_pool is None or fraud_pool is None:
        st.warning(
            f"Dataset not found at {DATASET_PATH}. Place creditcard.csv in dataset/ to test samples."
        )
    else:
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("Load Legitimate Sample", width="stretch"):
                sample_row = legit_pool.sample(n=1)
                sample_result = run_inference(sample_row, model, scaler, threshold)
                st.session_state["sample_row"] = sample_row
                st.session_state["sample_result"] = sample_result
                st.session_state["sample_kind"] = "Legitimate"
                st.session_state["prediction_history"].append(
                    {
                        "Fraud Probability (%)": round(
                            float(sample_result["_raw_prob"].iloc[0]) * 100, 2
                        ),
                        "Prediction": (
                            "Potential Fraud"
                            if int(sample_result["_raw_pred"].iloc[0]) == 1
                            else "Legitimate"
                        ),
                    }
                )
                st.rerun()

        with btn_col2:
            if st.button("Load Fraudulent Sample", type="primary", width="stretch"):
                sample_row = fraud_pool.sample(n=1)
                sample_result = run_inference(sample_row, model, scaler, threshold)
                st.session_state["sample_row"] = sample_row
                st.session_state["sample_result"] = sample_result
                st.session_state["sample_kind"] = "Fraudulent"
                st.session_state["prediction_history"].append(
                    {
                        "Fraud Probability (%)": round(
                            float(sample_result["_raw_prob"].iloc[0]) * 100, 2
                        ),
                        "Prediction": (
                            "Potential Fraud"
                            if int(sample_result["_raw_pred"].iloc[0]) == 1
                            else "Legitimate"
                        ),
                    }
                )
                st.rerun()

        if "sample_row" in st.session_state and "sample_result" in st.session_state:
            st.divider()
            st.markdown(f"### {st.session_state['sample_kind']} Sample Result")
            render_single_prediction(
                st.session_state["sample_row"],
                st.session_state["sample_result"],
                threshold,
            )

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------
st.divider()
st.subheader("Model Performance")
st.caption("Metrics from the Day 08 held-out test evaluation.")

performance = {
    "Accuracy": 99.95,
    "Precision": 98.59,
    "Recall": 73.68,
    "F1 Score": 84.34,
    "ROC-AUC": 97.52,
    "PR-AUC": 82.52,
}

p_col1, p_col2, p_col3 = st.columns(3)
with p_col1:
    st.metric("Accuracy", "99.95%")
    st.metric("Precision", "98.59%")
with p_col2:
    st.metric("Recall", "73.68%")
    st.metric("F1 Score", "84.34%")
with p_col3:
    st.metric("ROC-AUC", "97.52%")
    st.metric("PR-AUC", "82.52%")

performance_df = pd.DataFrame(
    {"Metric": list(performance.keys()), "Score (%)": list(performance.values())}
)
st.markdown("### Performance Comparison")
st.bar_chart(performance_df.set_index("Metric"))

# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------
st.divider()
st.subheader("Recent Prediction History")

if st.session_state["prediction_history"]:
    history_df = pd.DataFrame(st.session_state["prediction_history"])
    history_df.index = range(1, len(history_df) + 1)
    history_df.index.name = "Prediction ID"
    st.dataframe(
        history_df.tail(20).sort_index(ascending=False),
        width="stretch",
    )

    csv_history = history_df.to_csv().encode("utf-8")
    st.download_button(
        "Download Prediction History",
        data=csv_history,
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    if st.button("Clear Prediction History"):
        st.session_state["prediction_history"] = []
        st.rerun()
else:
    st.info("Prediction history will appear here.")

st.divider()
st.caption(
    "Academic demonstration only. Predictions are not a substitute "
    "for professional financial fraud investigation."
)
