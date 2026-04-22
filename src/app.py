from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import pickle
import os

app = FastAPI(title="Sales Forecasting API")
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load model and scaler
model = tf.keras.models.load_model(os.path.join(base_dir, 'models', 'sales_lstm_model.h5'))
with open(os.path.join(base_dir, 'models', 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

class SalesInput(BaseModel):
    last_7_days: list

@app.post("/predict")
def predict(data: SalesInput):
    if len(data.last_7_days) != 7:
        raise HTTPException(status_code=400, detail="Require 7 days of data")
    scaled = scaler.transform(np.array(data.last_7_days).reshape(-1, 1))
    reshaped = np.reshape(scaled, (1, 7, 1))
    prediction = model.predict(reshaped)
    final_val = scaler.inverse_transform(prediction)
    return {"forecast": float(final_val[0][0])}