import os
import requests
import streamlit as st

# Where the API lives. Locally it is localhost; in Docker we change it later.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Churn Predictor", page_icon="📉")
st.title("📉 Telco Customer Churn Predictor")
st.write("Fill in the customer details and click Predict.")

yes_no = ["Yes", "No"]
three_way = ["Yes", "No", "No internet service"]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Customer")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen (0 = no, 1 = yes)", [0, 1])
    partner = st.selectbox("Has partner", yes_no)
    dependents = st.selectbox("Has dependents", yes_no)
    tenure = st.slider("Tenure (months)", 0, 72, 12)

    st.subheader("Billing")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", yes_no)
    payment = st.selectbox("Payment method", [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ])
    monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
    total = st.number_input("Total charges", 0.0, 10000.0, 800.0)

with col2:
    st.subheader("Services")
    phone = st.selectbox("Phone service", yes_no)
    lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online security", three_way)
    backup = st.selectbox("Online backup", three_way)
    protection = st.selectbox("Device protection", three_way)
    support = st.selectbox("Tech support", three_way)
    tv = st.selectbox("Streaming TV", three_way)
    movies = st.selectbox("Streaming movies", three_way)

if st.button("Predict", type="primary"):
    data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": lines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }
    try:
        reply = requests.post(f"{API_URL}/predict", json=data, timeout=10)
        reply.raise_for_status()
        result = reply.json()
        prob = result["churn_probability"]

        st.divider()
        st.metric("Churn probability", f"{prob * 100:.1f}%")
        st.progress(prob)
        if prob >= 0.5:
            st.error("⚠️ This customer is likely to leave.")
        else:
            st.success("✅ This customer is likely to stay.")
    except Exception as e:
        st.warning("Could not reach the API. Is it running on port 8000?")
        st.caption(str(e))