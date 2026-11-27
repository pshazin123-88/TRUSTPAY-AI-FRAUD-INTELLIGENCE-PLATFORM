
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path.home() / "TRUSTPAY_AI"
MODEL_PATH = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="TRUSTPAY AI",
    page_icon="💳",
    layout="wide"
)

@st.cache_resource
def load_models():
    model = joblib.load(
        MODEL_PATH / "trustpay_final_baseline_model.pkl"
    )
    preprocessor = joblib.load(
        MODEL_PATH / "trustpay_final_preprocessor.pkl"
    )
    return model, preprocessor

model, preprocessor = load_models()

st.title("💳 TRUSTPAY AI")
st.subheader("AI-Powered Transaction Fraud Detection")
st.caption("Research and demonstration system using synthetic transaction data.")

st.divider()

st.header("Transaction Details")

col1, col2, col3 = st.columns(3)

with col1:
    transaction_amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=1500.0
    )
    avg_amount_30d = st.number_input(
        "Average Amount (30 Days)",
        min_value=0.0,
        value=1000.0
    )
    amount_deviation_ratio = st.number_input(
        "Amount Deviation Ratio",
        min_value=0.0,
        value=0.5
    )
    device_age_days = st.number_input(
        "Device Age (Days)",
        min_value=0,
        value=180
    )
    is_new_device = st.selectbox(
        "Is New Device?",
        [0, 1]
    )
    txn_count_1h = st.number_input(
        "Transactions in Last 1 Hour",
        min_value=0,
        value=2
    )

with col2:
    txn_count_24h = st.number_input(
        "Transactions in Last 24 Hours",
        min_value=0,
        value=5
    )
    distance_from_usual_km = st.number_input(
        "Distance from Usual Location (KM)",
        min_value=0.0,
        value=2.0
    )
    failed_pin_attempts_24h = st.number_input(
        "Failed PIN Attempts (24 Hours)",
        min_value=0,
        value=0
    )
    customer_tenure_days = st.number_input(
        "Customer Tenure (Days)",
        min_value=0,
        value=365
    )
    merchant_category = st.selectbox(
        "Merchant Category",
        [
            "Entertainment", "Food", "Grocery",
            "Healthcare", "Other", "Shopping",
            "Travel", "Utilities"
        ]
    )

with col3:
    payment_channel = st.selectbox(
        "Payment Channel",
        ["Online", "QR", "UPI"]
    )
    network_quality = st.selectbox(
        "Network Quality",
        ["Good", "Normal", "Poor"]
    )
    transaction_date = st.date_input(
        "Transaction Date",
        value=datetime.now().date()
    )
    transaction_time = st.time_input(
        "Transaction Time",
        value=datetime.now().time().replace(second=0, microsecond=0)
    )

st.divider()

if st.button("🔍 Analyze Transaction", type="primary"):

    transaction_datetime = datetime.combine(
        transaction_date,
        transaction_time
    )

    transaction_hour = transaction_datetime.hour
    transaction_day = transaction_datetime.weekday()
    transaction_month = transaction_datetime.month

    is_weekend = int(transaction_day >= 5)

    # Exact definition from Notebook 02, Cell 9
    is_night_transaction = int(
        0 <= transaction_hour < 5
    )

    log_transaction_amount = np.log1p(
        transaction_amount
    )

    log_avg_amount_30d = np.log1p(
        avg_amount_30d
    )

    transaction_velocity_ratio = (
        txn_count_1h / (txn_count_24h + 1)
    )

    input_data = pd.DataFrame([{
        "transaction_amount": transaction_amount,
        "avg_amount_30d": avg_amount_30d,
        "amount_deviation_ratio": amount_deviation_ratio,
        "device_age_days": device_age_days,
        "is_new_device": is_new_device,
        "txn_count_1h": txn_count_1h,
        "txn_count_24h": txn_count_24h,
        "distance_from_usual_km": distance_from_usual_km,
        "failed_pin_attempts_24h": failed_pin_attempts_24h,
        "customer_tenure_days": customer_tenure_days,
        "transaction_hour": transaction_hour,
        "transaction_day": transaction_day,
        "transaction_month": transaction_month,
        "is_weekend": is_weekend,
        "is_night_transaction": is_night_transaction,
        "log_transaction_amount": log_transaction_amount,
        "log_avg_amount_30d": log_avg_amount_30d,
        "transaction_velocity_ratio": transaction_velocity_ratio,
        "merchant_category": merchant_category,
        "payment_channel": payment_channel,
        "network_quality": network_quality
    }])

    transformed_data = preprocessor.transform(input_data)

    fraud_probability = model.predict_proba(
        transformed_data
    )[0][1]

    risk_score = fraud_probability * 100

    if risk_score < 30:
        risk_level = "Low"
    elif risk_score < 70:
        risk_level = "Medium"
    else:
        risk_level = "High"

    st.divider()
    st.header("Transaction Analysis Results")

    result1, result2, result3 = st.columns(3)

    result1.metric(
        "Fraud Probability",
        f"{risk_score:.2f}%"
    )

    result2.metric(
        "Risk Level",
        risk_level
    )

    result3.metric(
        "Model Classification",
        "Fraud" if fraud_probability >= 0.3306170798471567
        else "Legitimate"
    )

    st.progress(float(fraud_probability))

    st.info(
        "This is an experimental research prediction. "
        "It is not a real payment authorization or fraud decision."
    )

    with st.expander("View engineered features"):
        st.dataframe(input_data.T.rename(columns={0: "Value"}))

    with st.expander("Understand this prediction"):
        st.write(
            "The displayed probability is produced by the "
            "baseline Logistic Regression model. The risk bands "
            "are demonstration categories, not calibrated "
            "production risk levels."
        )
