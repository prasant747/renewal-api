from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Load saved artifacts
model = joblib.load("renewal_propensity_model.joblib")
onehot_encoder = joblib.load("encoder.joblib")
scaler = joblib.load("standard_scaler.joblib")

# FastAPI app
app = FastAPI(title="Healthcare Renewal Propensity Prediction API")

@app.get("/health")
def health():
    return {"status": "ok"}

# Input schema
class RenewalInput(BaseModel):
    customer_id: int
    age: float
    zone: str
    product_name: str
    gender: str
    ped_flag: int
    claim_indicator: int
    claim_amount: float
    claim_rejection: int
    health_checkup: int

# Prediction function
def predict_renewal_propensity(new_data):
    if isinstance(new_data, dict):
        new_data = pd.DataFrame([new_data])

    # One-hot encoding
    new_data_encoded = onehot_encoder.transform(new_data[['zone', 'product_name', 'gender']])
    new_data_encoded_df = pd.DataFrame(
        new_data_encoded,
        columns=onehot_encoder.get_feature_names_out(['zone', 'product_name', 'gender'])
    )
    new_data1 = pd.concat([new_data_encoded_df, new_data], axis=1)
    new_data1.drop(columns=['zone', 'product_name', 'gender'], inplace=True)

    # Scaling
    numeric_cols = ['age', 'claim_amount']
    new_data1[numeric_cols] = scaler.transform(new_data1[numeric_cols])

    # Prediction
    predictions = model.predict(new_data1)
    return int(predictions[0])

# API route
@app.post("/predict")
def predict(input_data: RenewalInput):
    data_dict = dict(input_data)
        
    prediction = predict_renewal_propensity(data_dict)
    return {
        "renewal_propensity": prediction,
        "message": "Prediction successful, see the prediction value."
    }




