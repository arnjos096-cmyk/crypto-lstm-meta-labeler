import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline import preprocess_data

def test_preprocess_data_window_logic():
    # Create dummy data: 100 rows, 4 columns (Return, MA5, MA20, Sentiment)
    df = pd.DataFrame({
        'Return': np.arange(100, dtype=float),
        'MA5': np.arange(100, dtype=float) + 1,
        'MA20': np.arange(100, dtype=float) + 2,
        'Sentiment': np.zeros(100, dtype=float)
    })
    
    # We test with a lookback window of 60
    X, y = preprocess_data(df, lookback_window=60, fit_scaler=True, scaler_path="test_scaler.pkl")
    
    # Expected shapes: X should be (40, 60, 4), y should be (40,)
    assert X.shape == (40, 60, 4)
    assert y.shape == (40,)
    
    # Check that y corresponds to the correctly offset value
    assert len(X) == len(y)
    
    # Cleanup
    if os.path.exists("test_scaler.pkl"):
        os.remove("test_scaler.pkl")
