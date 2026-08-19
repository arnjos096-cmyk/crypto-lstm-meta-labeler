# 📈 Live Market LSTM Predictor

An institutional-grade, real-time algorithmic trading bot that predicts crypto market momentum breakouts using PyTorch LSTMs, FinBERT Sentiment Analysis, and Alpaca's live WebSockets.

---

## 🧠 Core Architecture

### 1. Data Ingestion & Transformation (`data_pipeline.py`)
- **Stationary Features**: Raw prices are never fed directly to the model to avoid the "Lag Illusion." Inputs are converted into stationary features: Percentage Returns, Normalized High/Low Spread, Relative Volume Change, and RSI.
- **FinBERT Sentiment**: Live news headlines are scraped and evaluated by the `ProsusAI/finbert` NLP transformer model to append a quantified sentiment score (-1.0 to 1.0) to every bar.
- **Triple-Barrier Labeling**: Implements Lopez de Prado's Triple-Barrier method. By calculating rolling realized volatility, dynamic Profit-Take and Stop-Loss boundaries are set. This cures the "90% HOLD" class imbalance by forcing the model to learn genuine volatility breakouts rather than arbitrary price targets.

### 2. Deep Learning Engine (`model.py` & `train_synthetic.py`)
- **The Network**: A stacked, 2-layer Long Short-Term Memory (LSTM) recurrent neural network that ingests a 60-minute sliding window tensor `(Batch, 60, 5)`.
- **Synthetic Breakout Training**: The bot contains a specialized synthetic data generator (`synthetic_data.py`). It trains the LSTM on 10,000 mathematically perfect, noise-injected exponential momentum breakouts (including stop-loss fake-outs). This forces the neural network to strictly identify breakout geometries in the wild.

### 3. Live Trading Execution (`live_trader.py`)
- **WebSocket Streaming**: Connects directly to the Alpaca Crypto WebSocket (`CryptoFeed.US`) for penny-by-penny live market monitoring.
- **Rolling Buffer**: Maintains a continuous, 60-bar sliding window memory that processes incoming live ticks.
- **Dual-Layer Decision Logic**:
  - **Neural**: If `P(BUY)` or `P(SELL)` breaches strict configurable thresholds (`theta_buy = 0.60`), a market order is routed.
  - **Technical Fallback**: If the neural network flatlines in uncertainty, a fast/slow EMA Crossover circuit-breaker can override the bot to catch sudden mechanical trend shifts.
- **Precision Order Sizing**: Executions interface with the Alpaca API, specifically utilizing `close_position()` to prevent fractional-share wallet mismatches when liquidating crypto.

---

## 🚀 Getting Started

### 1. Pre-requisites
Ensure you have set up your `.env` file with your Alpaca API credentials:
```
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
```

### 2. Pipeline Commands
Generate labels and inspect the Triple-Barrier distribution shift:
```bash
python3 data_pipeline.py
```

Train the LSTM aggressively on idealized momentum structures:
```bash
python3 train_synthetic.py
```

Start the live 24/7 autonomous trading loop:
```bash
python3 live_trader.py
```