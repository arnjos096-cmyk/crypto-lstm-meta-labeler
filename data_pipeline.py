import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import pickle
import random
from transformers import pipeline
import logging

# We'll default to AAPL
DEFAULT_TICKER = "AAPL"
LOOKBACK_WINDOW = 60

# Initialize FinBERT pipeline
finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")

def apply_triple_barrier(df, pt_mult=2.0, sl_mult=2.0, t_events=15):
    """
    Applies the triple-barrier method to generate labels.
    Returns a numpy array of labels:
    2 = Buy (Profit-take hit first)
    0 = Sell (Stop-loss hit first)
    1 = Hold (Time barrier hit without touching PT or SL)
    """
    df_copy = df.copy()
    df_copy['Log_Return'] = np.log(df_copy['Close'] / df_copy['Close'].shift(1))
    df_copy['Vol'] = df_copy['Log_Return'].rolling(window=60).std()
    
    # Backfill early volatility NaNs
    df_copy['Vol'] = df_copy['Vol'].bfill()
    
    labels = np.full(len(df_copy), 1)
    
    highs = df_copy['High'].values
    lows = df_copy['Low'].values
    closes = df_copy['Close'].values
    vols = df_copy['Vol'].values
    
    for i in range(len(df_copy)):
        if pd.isna(vols[i]):
            continue
            
        pt_price = closes[i] * (1 + pt_mult * vols[i])
        sl_price = closes[i] * (1 - sl_mult * vols[i])
        
        for j in range(1, t_events + 1):
            if i + j >= len(df_copy):
                break
                
            # Assume worst case on same-bar hit (Stop Loss hit first)
            if lows[i+j] <= sl_price:
                labels[i] = 0
                break
            elif highs[i+j] >= pt_price:
                labels[i] = 2
                break
                
    return labels

def fetch_historical_news(ticker=DEFAULT_TICKER, period="7d", interval="1m"):
    """
    Mock historical news fetcher since most free APIs don't support 
    1-minute historical data fetching deep enough without strict limits.
    Returns a dataframe with timestamp and average sentiment score.
    """
    end = pd.Timestamp.utcnow()
    start = end - pd.Timedelta(days=7)
    date_rng = pd.date_range(start=start, end=end, freq='1min')
    
    # Generate sparse mock news sentiment (-1 to 1)
    # We'll assume news only happens every ~30 minutes on average
    scores = [random.uniform(-1, 1) if random.random() < 0.03 else np.nan for _ in range(len(date_rng))]
    
    news_df = pd.DataFrame({'Sentiment': scores}, index=date_rng)
    # Forward fill missing sentiment and fill initial NaNs with 0 (neutral)
    news_df['Sentiment'] = news_df['Sentiment'].ffill().fillna(0)
    
    return news_df

def fetch_live_news_sentiment(ticker=DEFAULT_TICKER):
    """
    Fetches the latest real headlines via yfinance and gets the aggregated sentiment.
    """
    try:
        clean_ticker = ticker.replace('/', '-') if '/' in ticker else ticker
        stock = yf.Ticker(clean_ticker)
        news_items = stock.news
        
        if not news_items:
            logging.warning(f"No news found for {ticker}. Defaulting sentiment to 0.0.")
            return 0.0
        
        total_score = 0.0
        count = 0
        
        for item in news_items:
            content = item.get('content', {})
            title = content.get('title')
            
            # Fallback for older yfinance versions that return a flat dict
            if not title:
                title = item.get('title')
                
            if not title:
                continue
                
            result = finbert(title)[0]
            label = result['label']
            score = result['score']
            
            if label == "positive":
                final_score = score
            elif label == "negative":
                final_score = -score
            else:
                final_score = 0.0
                
            logging.info(f"[Live News] Ticker: {ticker} | Headline: '{title}' | Sentiment: {final_score:.4f}")
            
            total_score += final_score
            count += 1
            
        if count == 0:
            return 0.0
            
        return total_score / count
        
    except Exception as e:
        logging.error(f"Error fetching news for {ticker}: {e}. Defaulting sentiment to 0.0.")
        return 0.0

def fetch_historical_data(ticker=DEFAULT_TICKER, period="7d", interval="1m"):
    """
    Fetches historical data using yfinance. 
    Max period for 1m interval is 7d.
    """
    data = yf.download(ticker, period=period, interval=interval)
    
    if data.empty:
        raise ValueError(f"No data fetched for {ticker}")
    
    # yf.download can return multi-level columns depending on version, let's flatten if needed
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
        
    df = data[['High', 'Low', 'Close', 'Volume']].copy()
    
    # Calculate stationary features
    df['Return'] = df['Close'].pct_change()
    df['Spread'] = (df['High'] - df['Low']) / df['Close']
    df['Volume_Change'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
    
    # Rolling Z-Score Normalization (100-bar window)
    for col in ['Return', 'Spread', 'Volume_Change']:
        # Small epsilon to avoid division by zero
        df[col] = (df[col] - df[col].rolling(window=100).mean()) / (df[col].rolling(window=100).std() + 1e-8)
        
    # RSI (14 period)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = (100 - (100 / (1 + rs))) / 100.0  # Normalized to 0-1
    
    # Target formulation: 5-minute forward cumulative return (Old Method)
    df['Forward_Return'] = (df['Close'].shift(-5) - df['Close']) / df['Close']
    
    conditions = [
        (df['Forward_Return'] > 0.0015),
        (df['Forward_Return'] < -0.0015)
    ]
    df['Target_Class_Old'] = np.select(conditions, [2, 0], default=1)
    
    # Triple-Barrier Labeling
    df['Target_Class'] = apply_triple_barrier(df, pt_mult=2.0, sl_mult=2.0, t_events=15)
    
    # Drop NaNs from features and forward shifts
    df = df.dropna()
    
    # Merge with mock historical news sentiment
    news_df = fetch_historical_news(ticker)
    
    # Ensure index is timezone aware to match yf output
    if df.index.tzinfo is None and news_df.index.tzinfo is not None:
        df.index = df.index.tz_localize('UTC')
    elif df.index.tzinfo is not None and news_df.index.tzinfo is None:
        news_df.index = news_df.index.tz_localize('UTC')
    
    # Drop timezone from both to safely join
    df.index = df.index.tz_localize(None)
    news_df.index = news_df.index.tz_localize(None)
    
    df = df.join(news_df, how='left')
    df['Sentiment'] = df['Sentiment'].ffill().fillna(0)
    
    return df

def preprocess_data(df, lookback_window=LOOKBACK_WINDOW):
    """
    Creates sliding window sequences from pre-normalized data.
    """
    features = df[['Return', 'Spread', 'Volume_Change', 'RSI', 'Sentiment']].values
    targets = df['Target_Class'].values
    
    X, y = [], []
    for i in range(lookback_window, len(features)):
        # Input: previous 60 minutes
        X.append(features[i-lookback_window:i, :])
        # Output: categorical class for the current minute
        y.append(targets[i])
        
    return np.array(X), np.array(y)

if __name__ == "__main__":
    df = fetch_historical_data("SOL-USD")
    print("Fetched data shape:", df.shape)
    
    print("\n--- Label Distribution Comparison ---")
    print("Old Static Thresholds (0=Sell, 1=Hold, 2=Buy):")
    print(df['Target_Class_Old'].value_counts(normalize=True).sort_index() * 100)
    
    print("\nNew Triple-Barrier Labels (0=Sell, 1=Hold, 2=Buy):")
    print(df['Target_Class'].value_counts(normalize=True).sort_index() * 100)
    
    X, y = preprocess_data(df)
    print("\nX shape:", X.shape)
    print("y shape:", y.shape)
