import joblib
import pandas as pd

# load saved model
model = joblib.load(
    "../models/churn_model.pkl"
)

# sample customer
customer = pd.DataFrame({
    "gender": ["Female"],
    "SeniorCitizen": [0],
    "Partner": ["Yes"],
    "Dependents": ["No"],
    "tenure": [5],
    "PhoneService": ["Yes"],
    "MultipleLines": ["No"],
    "InternetService": ["Fiber optic"],
    "OnlineSecurity": ["No"],
    "OnlineBackup": ["No"],
    "DeviceProtection": ["No"],
    "TechSupport": ["No"],
    "StreamingTV": ["Yes"],
    "StreamingMovies": ["Yes"],
    "Contract": ["Month-to-month"],
    "PaperlessBilling": ["Yes"],
    "PaymentMethod": ["Electronic check"],
    "MonthlyCharges": [95],
    "TotalCharges": [475]
})

prediction = model.predict(customer)

probability = model.predict_proba(customer)

print("Prediction:", prediction[0])

print(
    "Churn Probability:",
    probability[0][1]
)