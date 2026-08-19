import yfinance as yf
import pandas as pd
import numpy as np
import torch
import pickle
import matplotlib.pyplot as plt

from model import MarketPredictorLSTM
from data_pipeline import fetch_historical_data as fetch_return_data
from data_pipeline_price import fetch_historical_data as fetch_price_data

def run_backtest():
    print("Fetching 7 days of 1-minute data (maximum allowed by yfinance)...")
    df_return = fetch_return_data(period="7d", interval="1m")
    df_price = fetch_price_data(period="7d", interval="1m")
    
    # Ensure they align
    common_idx = df_return.index.intersection(df_price.index)
    df_return = df_return.loc[common_idx]
    df_price = df_price.loc[common_idx]
    
    print("Loading models and scalers...")
    with open("scaler.pkl", "rb") as f:
        scaler_return = pickle.load(f)
        
    with open("scaler_price.pkl", "rb") as f:
        scaler_price = pickle.load(f)
        
    features_return = df_return[['Return', 'MA5', 'MA20', 'Sentiment']].values
    scaled_return = scaler_return.transform(features_return)
    
    features_price = df_price[['Close', 'MA5', 'MA20', 'Sentiment']].values
    scaled_price = scaler_price.transform(features_price)
    
    model_return = MarketPredictorLSTM(input_size=4)
    model_return.load_state_dict(torch.load("lstm_model.pth", map_location="cpu", weights_only=True))
    model_return.eval()
    
    model_price = MarketPredictorLSTM(input_size=4)
    model_price.load_state_dict(torch.load("lstm_model_price.pth", map_location="cpu", weights_only=True))
    model_price.eval()
    
    lookback = 60
    price_model_preds = []
    return_model_preds = []
    
    actual_prices = df_price['Close'].values[lookback:]
    actual_returns = df_return['Return'].values[lookback:]
    timestamps = df_return.index[lookback:]
    current_prices = df_price['Close'].values[lookback-1:len(df_return)-1]
    
    print(f"Running inference over {len(actual_prices)} minutes...")
    for i in range(lookback, len(df_return)):
        X_ret = torch.FloatTensor(scaled_return[i-lookback:i]).unsqueeze(0)
        X_price = torch.FloatTensor(scaled_price[i-lookback:i]).unsqueeze(0)
        
        with torch.no_grad():
            pred_ret_scaled = model_return(X_ret).item()
            pred_price_scaled = model_price(X_price).item()
            
        dummy_ret = np.zeros((1, 4))
        dummy_ret[0, 0] = pred_ret_scaled
        pred_ret = scaler_return.inverse_transform(dummy_ret)[0, 0]
        
        dummy_price = np.zeros((1, 4))
        dummy_price[0, 0] = pred_price_scaled
        pred_price = scaler_price.inverse_transform(dummy_price)[0, 0]
        
        return_model_preds.append(pred_ret)
        price_model_preds.append(pred_price)
        
    results_df = pd.DataFrame({
        'timestamp': timestamps,
        'actual_price': actual_prices,
        'actual_return': actual_returns,
        'current_price': current_prices,
        'price_model_pred': price_model_preds,
        'return_model_pred': return_model_preds
    })
    
    # Generate signals
    results_df['price_signal'] = (results_df['price_model_pred'] > results_df['current_price']).astype(int)
    results_df['return_signal'] = (results_df['return_model_pred'] > 0).astype(int)
    
    # Shift signals to avoid lookahead bias
    results_df['price_signal_shifted'] = results_df['price_signal'].shift(1).fillna(0)
    results_df['return_signal_shifted'] = results_df['return_signal'].shift(1).fillna(0)
    
    # Calculate returns
    results_df['strat_return_price'] = results_df['price_signal_shifted'] * results_df['actual_return']
    results_df['strat_return_return_model'] = results_df['return_signal_shifted'] * results_df['actual_return']
    results_df['baseline_return'] = results_df['actual_return']
    
    results_df['cum_price'] = (1 + results_df['strat_return_price']).cumprod()
    results_df['cum_return_model'] = (1 + results_df['strat_return_return_model']).cumprod()
    results_df['cum_baseline'] = (1 + results_df['baseline_return']).cumprod()
    
    def calc_metrics(returns):
        cum_ret = (np.prod(1 + returns) - 1) * 100
        sharpe = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(252 * 390) 
        cum_series = (1 + returns).cumprod()
        drawdown = (cum_series / cum_series.cummax() - 1).min() * 100
        return cum_ret, sharpe, drawdown
        
    p_cum, p_sharpe, p_dd = calc_metrics(results_df['strat_return_price'])
    r_cum, r_sharpe, r_dd = calc_metrics(results_df['strat_return_return_model'])
    b_cum, b_sharpe, b_dd = calc_metrics(results_df['baseline_return'])
    
    print("\n" + "="*50)
    print("--- Backtest Results (7-Day 1-Min Data) ---")
    print("="*50)
    print(f"Price Model   -> Cum Ret: {p_cum:6.2f}%, Sharpe: {p_sharpe:5.2f}, Max DD: {p_dd:6.2f}%")
    print(f"Return Model  -> Cum Ret: {r_cum:6.2f}%, Sharpe: {r_sharpe:5.2f}, Max DD: {r_dd:6.2f}%")
    print(f"Buy & Hold    -> Cum Ret: {b_cum:6.2f}%, Sharpe: {b_sharpe:5.2f}, Max DD: {b_dd:6.2f}%")
    print("="*50)
    
    # Plotting
    plt.figure(figsize=(12, 6))
    plt.plot(results_df['timestamp'], results_df['cum_price'], label='Absolute Price Model', color='#e74c3c')
    plt.plot(results_df['timestamp'], results_df['cum_return_model'], label='Percentage Return Model', color='#2ecc71')
    plt.plot(results_df['timestamp'], results_df['cum_baseline'], label='Buy & Hold (Baseline)', color='#95a5a6', linestyle='--')
    
    plt.title('Backtest Comparison: Absolute Price vs. Percentage Return Models', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Cumulative Return (1.0 = 0%)', fontsize=12)
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('backtest_results.png', dpi=300, bbox_inches='tight')
    print("Saved plot to backtest_results.png")

if __name__ == '__main__':
    run_backtest()
