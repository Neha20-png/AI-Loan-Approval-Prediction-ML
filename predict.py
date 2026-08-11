import joblib
import pandas as pd

# Load model and encoders
model = joblib.load("Models/loan_approval_model.pkl")
education_encoder = joblib.load("Models/education_encoder.pkl")
self_employed_encoder = joblib.load("Models/self_employed_encoder.pkl")
loan_status_encoder = joblib.load("Models/loan_status_encoder.pkl")

# Input data
data = {
    "no_of_dependents": [2],
    "education": education_encoder.transform(["Graduate"]),
    "self_employed": self_employed_encoder.transform(["Yes"]),
    "income_annum": [600000],
    "loan_amount": [2000000],
    "loan_term": [12],
    "cibil_score": [750],
    "residential_assets_value": [500000],
    "commercial_assets_value": [0],
    "luxury_assets_value": [300000],
    "bank_asset_value": [400000]
}

df = pd.DataFrame(data)

# Feature Engineering
df["loan_income_ratio"] = df["loan_amount"] / df["income_annum"]

df["total_assets"] = (
    df["residential_assets_value"]
    + df["commercial_assets_value"]
    + df["luxury_assets_value"]
    + df["bank_asset_value"]
)

df["asset_loan_ratio"] = df["total_assets"] / df["loan_amount"]

# Prediction
prediction = model.predict(df)

# Convert prediction back to Approved / Rejected
result = loan_status_encoder.inverse_transform(prediction)[0].strip()

print("Prediction:", result)