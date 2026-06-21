import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from ta.volatility import BollingerBands, AverageTrueRange

FEATURE_COLS = [
    "RSI",
    "MACD",
    "MACD_signal",
    "MACD_diff",
    "SMA_20",
    "SMA_50",
    "BB_upper",
    "BB_lower",
    "BB_pct",
    "ATR",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    rsi = RSIIndicator(close=df["Close"], window=14)
    df["RSI"] = rsi.rsi()

    macd = MACD(close=df["Close"], window_slow=26, window_fast=12, window_sign=9)
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_diff"] = macd.macd_diff()

    df["SMA_20"] = SMAIndicator(close=df["Close"], window=20).sma_indicator()
    df["SMA_50"] = SMAIndicator(close=df["Close"], window=50).sma_indicator()

    bb = BollingerBands(close=df["Close"], window=20, window_dev=2)
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()
    df["BB_pct"] = bb.bollinger_pband()

    atr = AverageTrueRange(
        high=df["High"], low=df["Low"], close=df["Close"], window=14
    )
    df["ATR"] = atr.average_true_range()

    # Target: 1 se o próximo fechamento for maior que o atual, 0 caso contrário
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # Remove linhas com NaN (warmup dos indicadores) e última linha (sem target)
    df = df.dropna()
    # Remove a última linha — ela não tem target real (Close[t+1] não existe)
    df = df.iloc[:-1]

    return df
