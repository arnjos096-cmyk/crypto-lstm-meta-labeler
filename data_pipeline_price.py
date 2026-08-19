import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pickle
import random
from transformers import pipeline
import logging

DEFAULT_TICKER = "AAPL"
LOOKBACK_WINDOW = 60

finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")

def fetch_historical_news(ticker=DEFAULT_TICKER, period="7d", interval="1m"):
    end = pd.Timestamp.utcnow()
    start = end - pd.Timedelta(days=7)
    date_rng = pd.date_range(start=start, end=end, freq='1min')
    
    scores = [random.uniform(-1, 1) if random.random() < 0.03 else np.nan for _ in range(len(date_rng))]
    news_df = pd.DataFrame({'Sentiment': scores}, index=date_rng)
    news_df['Sentiment'] = news_df['Sentiment'].ffill().fillna(0)
    
    return news_df

def fetch_historical_data(ticker=DEFAULT_TICKER, period="7d", interval="1m"):
    data = yf.download(ticker, period=period, interval=interval)
    
    if data.empty:
        raise ValueError(f"No data fetched for {ticker}")
    
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
        
    df = data[['Close']].copy()
    
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    
    df = df.dropna()
    
    news_df = fetch_historical_news(ticker)
    
    if df.index.tzinfo is None and news_df.index.tzinfo is not None:
        df.index = df.index.tz_localize('UTC')
    elif df.index.tzinfo is not None and news_df.index.tzinfo is None:
        news_df.index = news_df.index.tz_localize('UTC')
    
    df.index = df.index.tz_localize(None)
    news_df.index = news_df.index.tz_localize(None)
    
    df = df.join(news_df, how='left')
    df['Sentiment'] = df['Sentiment'].ffill().fillna(0)
    
    return df

def preprocess_data(df, lookback_window=LOOKBACK_WINDOW, fit_scaler=True, scaler_path="scaler_price.pkl"):
    scaler = MinMaxScaler()
    
    features = df[['Close', 'MA5', 'MA20', 'Sentiment']].values
    
    if fit_scaler:
        scaled_data = scaler.fit_transform(features)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
    else:
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        scaled_data = scaler.transform(features)
        
    X, y = [], []
    for i in range(lookback_window, len(scaled_data)):
        X.append(scaled_data[i-lookback_window:i, :])
        y.append(scaled_data[i, 0])
        
    return np.array(X), np.array(y)
