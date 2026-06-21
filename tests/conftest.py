import pytest
import pandas as pd
import numpy as np

@pytest.fixture
def synthetic_ohlcv():
    np.random.seed(42)
    n = 300
    dates = pd.date_range(start="2021-01-01", periods=n, freq="B")
    close = 5.0 + np.cumsum(np.random.randn(n) * 0.02)
    df = pd.DataFrame({
        "Open":   close * (1 + np.random.randn(n) * 0.002),
        "High":   close * (1 + np.abs(np.random.randn(n)) * 0.005),
        "Low":    close * (1 - np.abs(np.random.randn(n)) * 0.005),
        "Close":  close,
        "Volume": np.random.randint(1_000_000, 5_000_000, n).astype(float),
    }, index=dates)
    return df
