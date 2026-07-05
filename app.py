import streamlit as st
import pandas as pd
import joblib


xgb_model = joblib.load("xgb_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")

st.set_page_config(
    page_title = "Customer Churn Prediction By SANSKAR",
    page_icon = "📊",
    layout = "centered"
)

st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer will churn or not.")

st.markdown("---")

gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])

Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.slider("Tenure (Months)", 0, 72, 12)
PhoneService = st.selectbox("Phone Service", ["Yes", "No"])

MultipleLines = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

InternetService = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

OnlineSecurity = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

OnlineBackup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

DeviceProtection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

TechSupport = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

StreamingTV = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

StreamingMovies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

Contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

PaperlessBilling = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

PaymentMethod = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

MonthlyCharges = st.number_input(
    "Monthly Charges",
    min_value = 0.0,
    max_value = 200.0,
    value = 70.0
)

TotalCharges = st.number_input(
    "Total Charges",
    min_value = 0.0,
    value = 1000.0
)



if st.button("Predict"):

    data = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }

    input_df = pd.DataFrame([data])

    
    input_df = pd.get_dummies(input_df)

    
    input_df = input_df.reindex(columns = model_columns, fill_value = 0)

    
    numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
    
    prediction = xgb_model.predict(input_df)[0]

    
    probability = xgb_model.predict_proba(input_df)[0][1]
    

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn")
        
    else:
        st.success("✅ Customer is likely to Stay")
        

    st.write(f"** Churn Probability: ** {probability : .2%}")