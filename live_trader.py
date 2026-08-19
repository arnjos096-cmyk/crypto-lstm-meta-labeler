import os
import json
import collections
import numpy as np
import pandas as pd
import yfinance as yf
import torch
import logging
from dotenv import load_dotenv

logging.basicConfig(format='%(asctime)s [%(levelname)s] %(message)s', level=logging.WARNING)

for logger_name in ["websockets", "urllib3", "yfinance", "peewee", "curl_cffi", "alpaca", "asyncio"]:
    logging.getLogger(logger_name).setLevel(logging.WARNING)

from alpaca.data.live.crypto import CryptoDataStream, CryptoFeed
from alpaca.data.historical.crypto import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from datetime import datetime, timedelta, timezone

from model import MarketPredictorLSTM
from data_pipeline import fetch_live_news_sentiment

load_dotenv()

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")

if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
    raise ValueError("Missing Alpaca API Keys. Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env")

# Initialize Alpaca Clients
trading_client = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True)
data_stream = CryptoDataStream(ALPACA_API_KEY, ALPACA_SECRET_KEY, feed=CryptoFeed.US) # Test CryptoFeed.US_1 if US stays dead

CONFIG_FILE = "config.json"
MAJOR_STOCKS = ["AAPL", "TSLA", "MSFT", "NVDA", "AMZN", "BTC/USD", "BTCUSD", "SOL/USD", "SOLUSD"]
TICKER = None
LOOKBACK = 60

# Global State Management
STATE = {
    "open_positions": 0
}

# Load Model
print("Loading model weights...")

model = MarketPredictorLSTM(input_size=5, output_size=3)
model.load_state_dict(torch.load("lstm_model.pth", map_location="cpu", weights_only=True))
model.eval()

# Buffer for 100 minutes of bars (need 60 for the model + 20 for MA20 = 80 min minimum)
historical_bars = list()

async def process_bar(bar):
    historical_bars.append({
        'High': float(bar.high),
        'Low': float(bar.low),
        'Close': float(bar.close),
        'Volume': float(bar.volume)
    })
    
    if len(historical_bars) > 100:
        historical_bars.pop(0)
    
    if len(historical_bars) < LOOKBACK + 20: 
        return
        
    df = pd.DataFrame(historical_bars)
    
    df['Return'] = df['Close'].pct_change()
    df['Spread'] = (df['High'] - df['Low']) / df['Close']
    df['Volume_Change'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
    
    # Live buffer z-score normalization
    for col in ['Return', 'Spread', 'Volume_Change']:
        df[col] = (df[col] - df[col].mean()) / (df[col].std() + 1e-8)
        
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = (100 - (100 / (1 + rs))) / 100.0
    
    sentiment = fetch_live_news_sentiment(TICKER)
    df['Sentiment'] = sentiment
    
    df = df.dropna()
    features = df[['Return', 'Spread', 'Volume_Change', 'RSI', 'Sentiment']].values
    features_window = features[-LOOKBACK:]
    
    X = torch.FloatTensor(features_window).unsqueeze(0)
    
    # Feature Variance Diagnostic
    print(f"[DIAGNOSTIC] Input Tensor Variance: {torch.var(X).item():.4f}")
    
    with torch.no_grad():
        logits = model(X)
        # Apply Temperature Scaling (T=0.5) to sharpen output distribution
        T = 0.5
        scaled_logits = logits / T
        probs = torch.softmax(scaled_logits, dim=-1).squeeze().numpy()
        
    prob_sell = probs[0]
    prob_hold = probs[1]
    prob_buy = probs[2]
    
    action = "HOLDING"
    
    # Signal Execution Logic
    theta_buy = 0.60
    theta_sell = 0.60
    
    if prob_buy >= theta_buy and STATE["open_positions"] == 0:
        action = "EXECUTING BUY"
        print(f"\n[TRIGGER] BUY fired: P(BUY) {prob_buy*100:.1f}% >= {theta_buy*100:.1f}%")
        try:
            market_order_data = MarketOrderRequest(
                symbol=TICKER,
                notional=100,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC
            )
            order = trading_client.submit_order(order_data=market_order_data)
            STATE["open_positions"] += 1
            print(f"[CONFIRMATION] BUY Order Executed for {TICKER}! ID: {order.id}")
        except Exception as e:
            print(f"[ERROR] Buy Order Rejected: {e}")
            
    elif prob_sell >= theta_sell and STATE["open_positions"] > 0:
        action = "EXECUTING SELL"
        print(f"\n[TRIGGER] SELL fired: P(SELL) {prob_sell*100:.1f}% >= {theta_sell*100:.1f}%")
        try:
            # Prevent insufficient balance rejections by closing the exact position
            order = trading_client.close_position(symbol=TICKER)
            STATE["open_positions"] -= 1
            print(f"[CONFIRMATION] SELL Order (Close Position) Executed for {TICKER}! ID: {order.id}")
        except Exception as e:
            print(f"[ERROR] Sell Order Rejected: {e}")

    sentiment_label = "POSITIVE" if sentiment > 0.1 else ("NEGATIVE" if sentiment < -0.1 else "NEUTRAL")
    
    print("\n" + "="*65)
    print(f"⏱️  [{bar.timestamp.strftime('%H:%M:%S UTC')}] {TICKER} @ ${bar.close:,.2f} (Vol: {bar.volume:,.2f})")
    print(f"📰 Sentiment: {sentiment:+.2f} ({sentiment_label})")
    print(f"🧠 Model: [SELL: {prob_sell*100:.1f}% | HOLD: {prob_hold*100:.1f}% | BUY: {prob_buy*100:.1f}%]")
    print(f"⚡ Action: {action.upper()}")
    print("="*65)

def start_live_feed():
    print(f"--- Starting Live LSTM Trader with Alpaca ---")
    
    print(f"Fetching historical pre-warm data for {TICKER}...")
    try:
        historical_client = CryptoHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(hours=6)
        
        request_params = CryptoBarsRequest(
            symbol_or_symbols=[TICKER],
            timeframe=TimeFrame.Minute,
            start=start_dt,
            end=end_dt,
            limit=500
        )
        bars = historical_client.get_crypto_bars(request_params)
        
        if TICKER in bars.data:
            ticker_bars = bars.data[TICKER]
            for bar in ticker_bars:
                historical_bars.append({
                    'High': float(bar.high),
                    'Low': float(bar.low),
                    'Close': float(bar.close),
                    'Volume': float(bar.volume)
                })
    except Exception as e:
        print(f"[PRE-WARM] Failed to fetch historical data from Alpaca: {e}")

    if len(historical_bars) < 80:
        print(f"[PRE-WARM] Alpaca returned only {len(historical_bars)} bars. Falling back to yfinance...")
        yf_ticker = TICKER.replace('/', '-') if '/' in TICKER else TICKER
        try:
            data = yf.download(tickers=yf_ticker, period='1d', interval='1m', progress=False)
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.droplevel(1)
            df = data[['High', 'Low', 'Close', 'Volume']].dropna()
            
            historical_bars.clear()
            for idx, row in df.iterrows():
                historical_bars.append({
                    'High': float(row['High']),
                    'Low': float(row['Low']),
                    'Close': float(row['Close']),
                    'Volume': float(row['Volume'])
                })
        except Exception as e:
            print(f"[PRE-WARM] Failed to fetch historical data from yfinance: {e}")

    sliced_buffer = historical_bars[-80:]
    historical_bars.clear()
    historical_bars.extend(sliced_buffer)

    if len(historical_bars) == 80:
        print(f"[PRE-WARM] Successfully loaded exactly {len(historical_bars)}/80 bars into buffer.")
    else:
        print(f"[PRE-WARM] WARNING: Buffer has {len(historical_bars)}/80 bars.")

    print(f"Subscribing to live minute bars for {TICKER}...")
    data_stream.subscribe_bars(process_bar, TICKER)
    
    try:
        print("WebSocket connected! Listening for incoming messages...")
        data_stream.run()
    except KeyboardInterrupt:
        print("\nLive trader safely shut down.")

def get_saved_ticker():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                data = json.load(f)
                return data.get("last_ticker", "AAPL")
        except Exception:
            pass
    return "AAPL"

def choose_ticker(saved_ticker):
    print(f"\nCurrently configured to trade: {saved_ticker}")
    choice = input("Press [Enter] to keep trading this stock, or type 'c' to change it: ").strip().lower()
    if choice == 'c':
        print("\nAvailable Major Stocks:")
        for i, stock in enumerate(MAJOR_STOCKS, 1):
            print(f"{i}. {stock}")
        try:
            sel = int(input(f"Select a number (1-{len(MAJOR_STOCKS)}): ").strip())
            return MAJOR_STOCKS[sel - 1]
        except (ValueError, IndexError):
            print("Invalid selection. Defaulting to AAPL.")
            return "AAPL"
    return saved_ticker

def save_ticker(active_ticker):
    with open(CONFIG_FILE, "w") as f:
        json.dump({"last_ticker": active_ticker}, f)
        
if __name__ == "__main__":
    saved_ticker = get_saved_ticker()
    active_ticker = choose_ticker(saved_ticker)
    save_ticker(active_ticker)
    TICKER = active_ticker
    start_live_feed()
