# This code is only used as a test answer.
# It is strictly prohibited to use for corporate products.



from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import torch
import numpy as np
from neuralnetwork import NeuralNetwork




app = FastAPI(title="Fraud Transaction Detector Devoteam X Rasyid 2025")
rf_model = joblib.load("rf_fraud_transaction.pkl")
xgb_model = joblib.load("xgb_fraud_transaction.pkl")

scaler = joblib.load("scaler_fraud_transaction.pkl")
input_dim = 7 
ann_model = NeuralNetwork(input_dim=input_dim)
ann_model.load_state_dict(torch.load("ann_fraud_transaction.pth", map_location="cpu"))
ann_model.eval()

class TransactionData(BaseModel):
    TransactionAmount: float
    AccountBalance: float
    TransactionDuration: float
    LoginAttempts: int
    CustomerAge: int
    TxCountPerHour: int

@app.get("/")
def home():
    return {"message": "Welcome to the Fraud Transaction Detector API"}

@app.post("/fraud-detection")
def detect_fraud(transaction: TransactionData):
    try:
        AmountToBalanceRatio = transaction.TransactionAmount / transaction.AccountBalance

        X = np.array([[
            transaction.TransactionAmount,
            transaction.AccountBalance,
            transaction.TransactionDuration,
            transaction.LoginAttempts,
            transaction.CustomerAge,
            transaction.TxCountPerHour,
            AmountToBalanceRatio
        ]])

        X_scaled = scaler.transform(X)

        results = {}
        rf_pred = rf_model.predict(X_scaled)[0]
        results["RANDOM_FOREST"] = "Fraud" if rf_pred == 1 else "Normal"

        xgb_pred = xgb_model.predict(X_scaled)[0]
        results["XGBOOST"] = "Fraud" if xgb_pred == 1 else "Normal"

        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        with torch.no_grad():
            ann_prob = ann_model(X_tensor).item() 

        ann_prediction = 1 if ann_prob > 0.5 else 0
        results["ANN"] = "Fraud" if ann_prediction == 1 else "Normal"
        return {"Predictions": results}

    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

if __name__ == "__main__": 
    import uvicorn 
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)