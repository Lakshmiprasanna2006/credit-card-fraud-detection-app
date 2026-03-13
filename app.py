import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load trained model
model = pickle.load(open("fraud_model.pkl", "rb"))

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title("💳 Credit Card Fraud Detection System")

st.write("Upload transaction data to detect fraudulent transactions.")

# File upload
uploaded_file = st.file_uploader("Upload Transaction CSV File", type=["csv"])

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Transaction Data")
    st.dataframe(data)

    if st.button("Detect Fraud"):

        try:

            # Model prediction
            predictions = model.predict(data)

            data["Prediction"] = predictions

            # Convert prediction to labels
            data["Prediction"] = data["Prediction"].map({0:"Legitimate", 1:"Fraud"})

            st.subheader("Prediction Results")
            st.dataframe(data)

            # Fraud count
            fraud_count = (predictions == 1).sum()
            legit_count = (predictions == 0).sum()

            st.subheader("Summary")

            col1, col2 = st.columns(2)

            col1.metric("Legitimate Transactions", legit_count)
            col2.metric("Fraud Transactions", fraud_count)

        except Exception as e:
            st.error("Error in prediction. Please ensure dataset has correct 30 features.")