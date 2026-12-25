# End-to-End Credit Card Fraud Detection System (Backend API)

## Project Overview
This repository contains the FastAPI backend (v1.1.0) for a production-ready Machine Learning pipeline that predicts fraudulent credit card transactions. Built to handle extreme class imbalance (0.167%), it uses SMOTE, an XGBoost classifier (selected via AUPRC evaluation), and a decoupled architecture connecting a Dockerized FastAPI backend on Hugging Face Spaces to a Streamlit frontend.

- **Live Streamlit Frontend:** [https://end-to-end-credit-card-fraud-detectiongit-bsdzhd84kzbzpbzrkb4p.streamlit.app/](https://end-to-end-credit-card-fraud-detectiongit-bsdzhd84kzbzpbzrkb4p.streamlit.app/)
- **Frontend Repository:** [https://github.com/amakzy/End-to-End-Credit-Card-Fraud-Detection](https://github.com/amakzy/End-to-End-Credit-Card-Fraud-Detection)
- **Live Backend Space (Hugging Face):** [https://huggingface.co/spaces/Amakxy/credit_card_fraud_detection_api](https://huggingface.co/spaces/Amakxy/credit_card_fraud_detection_api)
- **Kaggle Dataset Link:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Architecture & Endpoints
- **Model & Scaler:** XGBoost Classifier (`fraud_model.pkl`) + Scikit-Learn Scaler (`scaler.pkl`) for `Time` and `Amount`
- **Backend:** FastAPI + Uvicorn (Docker Port `7860`)
- **Frontend:** Streamlit

### Available Endpoints
- `GET /` — Root status & documentation link (`/docs`)
- `GET /health` — Health check (`{"status": "active"}`)
- `POST /predict` — Single transaction inference (`Time`, `V1`–`V28`, `Amount`)
- `POST /predict_batch` — Vectorized batch inference for CSV uploads (`transactions` list)

## Local Setup Instructions
1. Clone this repository to your local machine:
   ```bash
   git clone https://github.com/amakzy/End-to-End-Credit-Card-Fraud-Detection-Backend.git
   cd End-to-End-Credit-Card-Fraud-Detection-Backend
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the backend locally on port `7860`:
   ```bash
   uvicorn main:app --reload --port 7860
   ```
   *Your backend will run locally at `http://127.0.0.1:7860` (Swagger docs at `http://127.0.0.1:7860/docs`).*
