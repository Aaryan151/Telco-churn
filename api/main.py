import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Churn Prediction API")

# Load the saved model once, when the API starts
model = joblib.load("models/churn_pipeline.pkl")


# This class lists every field the API expects (and its type)
class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])  # one-row table
    prob = float(model.predict_proba(row)[0][1])  # chance of churn
    return {
        "churn_probability": round(prob, 3),
        "prediction": "Will churn" if prob >= 0.5 else "Will stay",
    }