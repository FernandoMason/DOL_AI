from pathlib import Path
import pandas as pd
import yfinance as yf

CACHE_PATH = Path("data/usdbrl_raw.csv")


def fetch_data(period_years: int = 5) -> pd.DataFrame:
    if CACHE_PATH.exists():
        df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
        return _clean_data(df)

    ticker = yf.Ticker("USDBRL=X")
    raw = ticker.history(period=f"{period_years}y")
    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = _clean_data(df)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_PATH)
    return df


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna()
    df = df[df["Close"] > 0]
    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()
    return df
