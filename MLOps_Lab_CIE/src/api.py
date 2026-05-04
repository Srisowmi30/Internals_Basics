from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import json
import os

app = FastAPI()

model = joblib.load("models/model.pkl")

class Input(BaseModel):
    cement_kg: float = Field(..., ge=200, le=500)
    water_ratio: float = Field(..., ge=0.3, le=0.6)
    aggregate_size_mm: float = Field(..., ge=5, le=25)
    curing_days: int = Field(..., ge=3, le=28)

@app.get("/heartbeat")
def heartbeat():
    return {"status": "running", "model": "best_model", "version": "1.0"}

@app.post("/predict")
def predict(data: Input):
    df = pd.DataFrame([data.dict()])
    pred = model.predict(df)[0]

    result = {
        "health_endpoint": "/heartbeat",
        "predict_endpoint": "/predict",
        "port": 8080,
        "health_response": {"status": "running", "model": "best_model", "version": "1.0"},
        "test_input": data.dict(),
        "prediction": float(pred)
    }

    with open("results/step2_s4.json", "w") as f:
        json.dump(result, f, indent=2)

    return {"prediction": float(pred)}