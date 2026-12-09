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
    """Scale Time/Amount, run XGBoost inference, and return predictions."""
    features_df = df.drop(columns=["Class"], errors="ignore")[FEATURE_COLUMNS].copy()
    features_df[["Time", "Amount"]] = scaler.transform(features_df[["Time", "Amount"]])

    probabilities = model.predict_proba(features_df)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results_df = df.drop(columns=["Class"], errors="ignore").copy()
    results_df["Fraud_Probability"] = probabilities
    results_df["Prediction"] = predictions
    results_df["Classification"] = np.where(
        predictions == 1, "Potential Fraud", "Legitimate"
    )
    return results_df


def render_single_prediction(sample_row: pd.DataFrame, model, scaler, threshold: float):
    """Display model prediction for a single sample independently of its known label."""
    actual_class = int(sample_row["Class"].iloc[0]) if "Class" in sample_row.columns else None
    result_df = run_inference(sample_row, model, scaler, threshold)

    fraud_prob = float(result_df["Fraud_Probability"].iloc[0])
    prediction = int(result_df["Prediction"].iloc[0])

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
        match_text = "Matches model prediction" if prediction == actual_class else "Differs from model prediction"
        st.info(f"Dataset Ground Truth (for comparison only): **{actual_label}** — {match_text}.")

    with st.expander("View transaction features"):
        st.dataframe(sample_row.drop(columns=["Class"], errors="ignore"), width="stretch")


model, scaler, threshold = load_artifacts()

st.title("Credit Card Fraud Detection")
st.write(
    "Analyze bulk credit card transactions from a CSV file or test individual "
    "legitimate and fraudulent samples from the dataset."
)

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
                    results_df = run_inference(uploaded_df, model, scaler, threshold)
                    fraud_count = int((results_df["Prediction"] == 1).sum())
                    legit_count = len(results_df) - fraud_count

                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.metric("Total Transactions", f"{len(results_df):,}")
                    with m2:
                        st.metric("Potential Fraud Detected", f"{fraud_count:,}")
                    with m3:
                        st.metric("Legitimate Transactions", f"{legit_count:,}")

                    st.dataframe(results_df, width="stretch")

                    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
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
            if st.button("Load Legitimate Sample", use_container_width=True):
                st.session_state["sample_row"] = legit_pool.sample(n=1)
                st.session_state["sample_kind"] = "Legitimate"
        with btn_col2:
            if st.button("Load Fraudulent Sample", type="primary", use_container_width=True):
                st.session_state["sample_row"] = fraud_pool.sample(n=1)
                st.session_state["sample_kind"] = "Fraudulent"

        if "sample_row" in st.session_state:
            st.divider()
            st.markdown(f"### {st.session_state['sample_kind']} Sample Result")
            render_single_prediction(
                st.session_state["sample_row"], model, scaler, threshold
            )

st.divider()
st.caption(
    "Academic demonstration only. Predictions are not a substitute "
    "for professional financial fraud investigation."
)
