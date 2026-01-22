import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

# ------------------ LOAD MODELS ------------------
# Load saved models and scaler
linear_model = pickle.load(open("svm_linear.pkl", "rb"))
poly_model = pickle.load(open("svm_poly.pkl", "rb"))
rbf_model = pickle.load(open("svm_rbf.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ------------------ APP UI ------------------
st.title("Smart Loan Approval System")
st.write("This system uses Support Vector Machines to predict loan approval.")

# Input Section
st.sidebar.header("Applicant Details")

applicant_income = st.sidebar.number_input("Applicant Income", min_value=0, value=5000)
loan_amount = st.sidebar.number_input("Loan Amount", min_value=0, value=100)
credit_history = st.sidebar.selectbox("Credit History", ["Yes", "No"])
employment_status = st.sidebar.selectbox("Employment Status", ["Graduate", "Not Graduate"])
property_area = st.sidebar.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Model Selection
model_choice = st.sidebar.radio("Choose SVM Kernel", ("Linear SVM", "Polynomial SVM", "RBF SVM"))

# Prediction button
if st.sidebar.button("Check Loan Eligibility"):

    # ------------------ PREPROCESSING ------------------

    # Create dataframe with all required columns
    input_data = pd.DataFrame({
        "Gender": [1],                # default
        "Married": [1],               # default
        "Dependents": [0],            # default
        "Education": [employment_status],
        "Self_Employed": [0],         # default
        "ApplicantIncome": [applicant_income],
        "CoapplicantIncome": [0],     # default
        "LoanAmount": [loan_amount],
        "Loan_Amount_Term": [360],    # default
        "Credit_History": [1 if credit_history == "Yes" else 0],
        "Property_Area": [property_area]
    })

    # Encode exactly same as notebook
    input_data["Education"] = input_data["Education"].map({"Graduate": 1, "Not Graduate": 0})
    input_data["Property_Area"] = input_data["Property_Area"].map({"Urban": 2, "Semiurban": 1, "Rural": 0})

    # Scale using same scaler
    input_scaled = scaler.transform(input_data)

    # Choose model
    if model_choice == "Linear SVM":
        model = linear_model
    elif model_choice == "Polynomial SVM":
        model = poly_model
    else:
        model = rbf_model

    # Prediction
    pred = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][pred]

    # Output
    if pred == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.write("**Model Used:**", model_choice)
    st.write("**Confidence Score:**", round(prob * 100, 2), "%")
    st.write("Based on credit history and income pattern, the applicant is likely/unlikely to repay the loan.")
