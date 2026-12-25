from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conlist
import joblib
import numpy as np
import pandas as pd
import uvicorn
import sys

# Initialize FastAPI with metadata for Swagger UI
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="High-performance Python 3.12 Anomaly Detection API",
    version="1.1.0"
)

# Root endpoint for Hugging Face Health Checks (Prevents 'Starting' loop)
@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "Fraud Detection API is active. Vectorized batch processing enabled.",
        "documentation": "/docs"
    }

# Attempt to load model files into memory at startup
try:
    model = joblib.load('fraud_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("Optimization: Models and Scalers successfully cached in RAM.")
except Exception as e:
    print(f"CRITICAL STARTUP ERROR: {e}")
    sys.exit(1)

# --- Pydantic Schemas for Data Validation ---

class TransactionInput(BaseModel):
    Time: float
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float; V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float

class PredictionOutput(BaseModel):
    prediction: int
    probability: float
    message: str

# Optimized Batch model: expects a list of transactions
class BatchInput(BaseModel):
    transactions: conlist(TransactionInput, min_length=1)

class BatchPredictionOutput(BaseModel):
    predictions: list[int]
    probabilities: list[float]

# --- API Endpoints ---

@app.get("/health", tags=["System"])
def health_check():
    return {"status": "active"}

@app.post("/predict", response_model=PredictionOutput, tags=["Inference"])
def predict_fraud(transaction: TransactionInput):
    """Single transaction inference endpoint."""
    try:
        # Scale Time and Amount
        scaled_values = scaler.transform([[transaction.Time, transaction.Amount]])
        
        # Prepare feature vector in exact training order: [Time, V1-V28, Amount]
        tx_dict = transaction.model_dump()
        features = [scaled_values[0][0]] + [tx_dict[f'V{i}'] for i in range(1, 29)] + [scaled_values[0][1]]
        
        final_features = np.array([features])
        
        prediction = int(model.predict(final_features)[0])
        probability = float(model.predict_proba(final_features)[0][1])
        msg = "Fraudulent transaction detected." if prediction == 1 else "Transaction verified as normal."
            
        return {"prediction": prediction, "probability": probability, "message": msg}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict_batch", response_model=BatchPredictionOutput, tags=["Inference"])
def predict_fraud_batch(data: BatchInput):
    """
    Vectorized batch inference endpoint. 
    Processes entire CSV uploads in a single matrix operation.
    """
    try:
        # 1. Vectorized ingestion into DataFrame
        df = pd.DataFrame([t.model_dump() for t in data.transactions])

        # 2. Vectorized scaling for speed (Processes all rows at once)
        scaled_features = scaler.transform(df[['Time', 'Amount']])
        df['Time'] = scaled_features[:, 0]
        df['Amount'] = scaled_features[:, 1]
        
        # 3. Align feature columns to match the model's expected training order
        feature_columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
        final_features = df[feature_columns]

        # 4. Vectorized model inference (Zero loops)
        predictions = model.predict(final_features)
        probabilities = model.predict_proba(final_features)[:, 1]
        
        return {
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist()
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    # Internal port for Hugging Face is 7860
    uvicorn.run("main:app", host="0.0.0.0", port=7860)