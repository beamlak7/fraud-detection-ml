import streamlit as st
import pandas as pd
import joblib

# Load the saved machine learning pipeline
model = joblib.load('fraud_detection_pipeline.pkl')

st.title("💳 Financial Fraud Detection App")
st.markdown("Enter transaction details below to evaluate the risk of fraudulent activity.")
st.divider()

# Interactive User Inputs
transaction_type = st.selectbox(
    "Transaction Type", 
    ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
)

amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=1000.0)
oldbalanceOrg = st.number_input("Sender Old Balance ($)", min_value=0.0, value=10000.0)
newbalanceOrig = st.number_input("Sender New Balance ($)", min_value=0.0, value=9000.0)
oldbalanceDest = st.number_input("Receiver Old Balance ($)", min_value=0.0, value=0.0)
newbalanceDest = st.number_input("Receiver New Balance ($)", min_value=0.0, value=0.0)

# Prediction Logic
if st.button("Evaluate Transaction Risk"):
    # Convert user inputs into a DataFrame matching model requirements
    input_data = pd.DataFrame([{
        'type': transaction_type,
        'amount': amount,
        'oldbalanceOrg': oldbalanceOrg,
        'newbalanceOrig': newbalanceOrig,
        'oldbalanceDest': oldbalanceDest,
        'newbalanceDest': newbalanceDest
    }])

    # Get model prediction (0 = Safe, 1 = Fraud)
    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.error("⚠️ WARNING: High Risk! This transaction is flagged as potential FRAUD.")
    else:
        st.success("✅ CLEAN: This transaction appears legitimate and safe.")