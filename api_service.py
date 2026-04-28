from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

# 1. Initialize FastAPI App
app = FastAPI(
    title="Customer Churn Prediction API",
    description="A real-time scoring service to predict the probability of customer churn.",
    version="1.0.0"
)

# 2. Load the trained model
# Ensure the model exists before starting the API
MODEL_PATH = 'models/churn_model.joblib'
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_PATH}. Please run main.py first.")

# 3. Define the Input Data Schema (What the user sends)
class CustomerData(BaseModel):
    tenure_months: int
    monthly_charges: float
    support_tickets: int
    usage_drop_pct: float
    is_autopay: int

    # Example data for API Documentation
    class Config:
        json_schema_extra = {
            "example": {
                "tenure_months": 12,
                "monthly_charges": 75.5,
                "support_tickets": 4,
                "usage_drop_pct": 0.65,
                "is_autopay": 1
            }
        }

# 4. Define the Prediction Endpoint
@app.post("/predict", tags=["ML Prediction"])
def predict_churn(data: CustomerData):
    """
    Takes customer behavior data and returns churn probability and status.
    """
    try:
        # Prepare input for the model
        input_features = np.array([[
            data.tenure_months,
            data.monthly_charges,
            data.support_tickets,
            data.usage_drop_pct,
            data.is_autopay
        ]])

        # Get Prediction and Probability
        prediction = int(model.predict(input_features)[0])
        probability = float(model.predict_proba(input_features)[0][1])

        # Business Logic for Risk Level
        risk_level = "High" if probability > 0.7 else "Medium" if probability > 0.3 else "Low"

        return {
            "prediction": "Churn" if prediction == 1 else "Retained",
            "churn_probability": f"{probability * 100:.2f}%",
            "risk_status": risk_level,
            "action_recommendation": "Offer discount/Loyalty program" if prediction == 1 else "Standard Engagement"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 5. Root Endpoint
@app.get("/")
def read_root():
    return {"message": "Welcome to the Churn Prediction API. Go to /docs for interactive UI."}