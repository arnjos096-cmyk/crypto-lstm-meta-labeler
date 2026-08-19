from fastapi import FastAPI, BackgroundTasks
import yfinance as yf
from apscheduler.schedulers.background import BackgroundScheduler
import torch
import numpy as np
from sqlalchemy.orm import Session
from datetime import datetime
import pickle
import logging

from database import SessionLocal, Prediction
from model import MarketPredictorLSTM
from data_pipeline import fetch_historical_data, preprocess_data, fetch_live_news_sentiment

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Live Market LSTM Predictor with Sentiment")

# Load model and scaler globally
model = MarketPredictorLSTM(input_size=4)
model.load_state_dict(torch.load("lstm_model.pth", map_location="cpu"))
model.eval()

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Global configuration
TICKER = "AAPL"
LOOKBACK_WINDOW = 60

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def generate_prediction(ticker: str, db: Session):
    """
    Fetches the latest data, processes it, and generates a prediction.
    """
    # Fetch at least 65 minutes of data so moving averages can be calculated
    df = fetch_historical_data(ticker, period="1d", interval="1m")
    
    # Needs to be at least lookback_window
    if len(df) < LOOKBACK_WINDOW:
        return None, None
        
    # Get live sentiment
    live_sentiment = fetch_live_news_sentiment(ticker)
    
    # The dataframe already has a 'Sentiment' column from fetch_historical_data, 
    # but we will overwrite the very last row (the current live minute) with the actual live sentiment score
    df.iloc[-1, df.columns.get_loc('Sentiment')] = live_sentiment
    
    # Scale data
    features = df[['Return', 'MA5', 'MA20', 'Sentiment']].values
    scaled_data = scaler.transform(features)
    
    # Get last 60 points
    last_60 = scaled_data[-LOOKBACK_WINDOW:]
    X_input = torch.FloatTensor(last_60).unsqueeze(0)  # Shape: (1, 60, 4)
    
    with torch.no_grad():
        pred_scaled = model(X_input)
    
    # Inverse transform to get predicted return
    dummy = np.zeros((1, 4))
    dummy[0, 0] = pred_scaled.item()
    pred_return = scaler.inverse_transform(dummy)[0, 0]
    
    actual_price = df['Close'].iloc[-1]
    
    # Calculate projected absolute price from the percentage return
    pred_actual = actual_price * (1 + pred_return)
    
    # Log to SQLite
    prediction_entry = Prediction(
        timestamp=datetime.utcnow(),
        ticker=ticker,
        actual_price=float(actual_price),
        predicted_price=float(pred_actual)
    )
    db.add(prediction_entry)
    db.commit()
    db.refresh(prediction_entry)
    
    return float(actual_price), float(pred_actual)

def scheduled_job():
    logging.info(f"[{datetime.utcnow()}] Simulating live market poll for {TICKER}")
    db = SessionLocal()
    try:
        generate_prediction(TICKER, db)
    except Exception as e:
        logging.error(f"Error during scheduled job: {e}")
    finally:
        db.close()

scheduler = BackgroundScheduler()
scheduler.add_job(scheduled_job, 'interval', seconds=60)

@app.on_event("startup")
def startup_event():
    scheduler.start()

@app.on_event("shutdown")
def shutdown_event():
    scheduler.shutdown()

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/predict/{ticker}")
def predict(ticker: str):
    db = SessionLocal()
    try:
        actual, pred = generate_prediction(ticker, db)
        if actual is None:
            return {"error": "Not enough data"}
        return {
            "ticker": ticker,
            "actual_price": actual,
            "predicted_price": pred,
            "timestamp": datetime.utcnow()
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        db.close()
