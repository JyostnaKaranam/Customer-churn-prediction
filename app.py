import streamlit as st
import pandas as pd
import joblib

model = joblib.load(
    "models/churn_model.pkl"
)

st.title(
    "Customer Churn Prediction System"
)


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.write(
    "Predict whether a telecom customer is likely to churn."
)

st.info(
"""
This system predicts whether a telecom customer is likely to leave the service.
The prediction is based on customer demographics, subscription details,
service usage and billing information.
"""
)


st.header("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)
    partner = st.selectbox(
    "Partner",
    ["Yes", "No"]
)
    
    tenure = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=100,
    
)
    
with col2:
    
    senior_citizen = st.selectbox(
    "Senior Citizen",
    [0, 1]
)
    dependents = st.selectbox(
    "Dependents",
    ["Yes", "No"]
)
    contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)
    

st.header("📡 Service Information")


col3, col4 = st.columns(2)

with col3:
    
    phone_service = st.selectbox(
    "Phone Service",
    ["Yes", "No"]
)
    internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)  
    online_backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)
    tech_support = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)
    streaming_movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)
    
    
with col4:
    multiple_lines = st.selectbox(
    "Multiple Lines",
    ["Yes", "No", "No phone service"]
)
    online_security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)   
      
    device_protection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)
    
    streaming_tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)
    
    
st.header("💳 Billing Information") 
col5, col6 = st.columns(2) 
with col5:
    payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)
    paperless_billing = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)
   
with col6:
    monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    
) 
    total_charges = st.number_input(
    "Total Charges",
    min_value=0.0,
    
)
    

if st.button("Predict Churn"):
        customer = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
        
    })
        
prediction = model.predict(customer)[0]
probability = model.predict_proba(customer)[0][1]


#Display Result

st.subheader("Prediction Result")

if probability >= 0.7:
    st.error(
        f"HIGH RISK CUSTOMER\n\nChurn Probability: {probability:.2%}"
    )
    st.write(
        "Recommendation: Contact customer immediately and offer retention benefits."
    )

elif probability >= 0.4:
    st.warning(
        f"MEDIUM RISK CUSTOMER\n\nChurn Probability: {probability:.2%}"
    )
    
    st.write(
        "Recommendation: Monitor customer and send promotional offers."
    )

else:
    st.success(
        f"LOW RISK CUSTOMER\n\nChurn Probability: {probability:.2%}"
    )
    
    st.write(
        "Recommendation: Customer is likely to stay."
    )
    
    


