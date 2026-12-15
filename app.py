import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")

st.title("Customer Churn Predictor")
st.write("This app predicts if a customer of an Iranian telecom company will leave (churn) or stay. Enter the customer's details and press Predict.")

complains = st.selectbox("Did the customer complain?", ["No", "Yes"])
status = st.selectbox("Status", ["Active", "Inactive"])
tariff = st.selectbox("Tariff Plan", ["Pay as you go", "Contractual"])
call_failure = st.number_input("Number of call failures", min_value=0, max_value=40, value=5)
subscription = st.slider("Subscription length (months)", 3, 47, 30)
charge = st.slider("Charge amount (0 = lowest, 10 = highest)", 0, 10, 1)
seconds = st.number_input("Total seconds of calls", min_value=0, max_value=20000, value=3000)
freq_use = st.number_input("Number of calls", min_value=0, max_value=300, value=50)
freq_sms = st.number_input("Number of SMS", min_value=0, max_value=600, value=20)
distinct = st.number_input("Number of different called numbers", min_value=0, max_value=100, value=20)
age_group = st.slider("Age group (1 = youngest, 5 = oldest)", 1, 5, 3)
value = st.number_input("Customer value", min_value=0.0, max_value=2500.0, value=200.0)

if st.button("Predict"):
    complains_num = 1 if complains == "Yes" else 0
    status_num = 1 if status == "Inactive" else 0
    tariff_num = 1 if tariff == "Contractual" else 0
    complain_inactive = 1 if complains_num == 1 and status_num == 1 else 0

    customer = pd.DataFrame({
        'Call  Failure': [call_failure],
        'Complains': [complains_num],
        'Subscription  Length': [subscription],
        'Charge  Amount': [charge],
        'Seconds of Use': [seconds],
        'Frequency of use': [freq_use],
        'Frequency of SMS': [freq_sms],
        'Distinct Called Numbers': [distinct],
        'Age Group': [age_group],
        'Tariff Plan': [tariff_num],
        'Status': [status_num],
        'Customer Value': [value],
        'Complain & Inactive': [complain_inactive]
    })

    num_cols = list(scaler.feature_names_in_)
    customer[num_cols] = scaler.transform(customer[num_cols])
    customer = customer[model.feature_names_in_]

    prediction = model.predict(customer)[0]

    if prediction == 1:
        st.error("Prediction: this customer will LEAVE (churn)")
    else:
        st.success("Prediction: this customer will STAY")