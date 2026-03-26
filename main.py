from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn
import sys

app = FastAPI(title="Credit Card Fraud Detection API", version="1.0.0")

# Critical: Fail fast if models are missing. Do not allow zombie API to boot.
try:
    model = joblib.load('fraud_model.pkl')
    scaler = joblib.load('scaler.pkl')
except Exception as e:
    print(f"CRITICAL STARTUP ERROR: Failed to load .pkl files. Ensure they are in the directory. Details: {e}")
    sys.exit(1) # Halt execution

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

@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "active"}

@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
def predict_fraud(transaction: TransactionInput):
    try:
        # Scale Time and Amount
        scaled_values = scaler.transform([[transaction.Time, transaction.Amount]])
        
        # Reconstruct features: [Time, V1-V28, Amount]
        features = [scaled_values[0][0]]
        tx_dict = transaction.model_dump()
        features.extend([tx_dict[f'V{i}'] for i in range(1, 29)])
        features.append(scaled_values[0][1])
        
        final_features = np.array([features])
        
        # Inference
        prediction = int(model.predict(final_features)[0])
        probability = float(model.predict_proba(final_features)[0][1])
        
        msg = "Fraudulent transaction detected." if prediction == 1 else "Transaction verified as normal."
            
        return {"prediction": prediction, "probability": probability, "message": msg}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=7860)
