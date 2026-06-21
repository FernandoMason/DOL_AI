import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from src.data_fetcher import fetch_data, _clean_data


def test_clean_data_removes_nulls(synthetic_ohlcv):
    dirty = synthetic_ohlcv.copy()
    dirty.iloc[5] = None
    result = _clean_data(dirty)
    assert result.isnull().sum().sum() == 0


def test_clean_data_removes_zero_close(synthetic_ohlcv):
    dirty = synthetic_ohlcv.copy()
    dirty.iloc[3, dirty.columns.get_loc("Close")] = 0
    result = _clean_data(dirty)
    assert (result["Close"] > 0).all()


def test_clean_data_removes_duplicates(synthetic_ohlcv):
    dirty = pd.concat([synthetic_ohlcv, synthetic_ohlcv.iloc[:5]])
    result = _clean_data(dirty)
    assert result.index.is_unique


def test_clean_data_sorted(synthetic_ohlcv):
    shuffled = synthetic_ohlcv.sample(frac=1, random_state=42)
    result = _clean_data(shuffled)
    assert result.index.is_monotonic_increasing


def test_fetch_data_uses_cache(tmp_path, synthetic_ohlcv, monkeypatch):
    cache_file = tmp_path / "usdbrl_raw.csv"
    synthetic_ohlcv.to_csv(cache_file)

    import src.data_fetcher as mod
    monkeypatch.setattr(mod, "CACHE_PATH", cache_file)

    result = fetch_data()
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_fetch_data_downloads_when_no_cache(tmp_path, synthetic_ohlcv, monkeypatch):
    cache_file = tmp_path / "usdbrl_raw.csv"

    import src.data_fetcher as mod
    monkeypatch.setattr(mod, "CACHE_PATH", cache_file)

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = synthetic_ohlcv
    with patch("src.data_fetcher.yf.Ticker", return_value=mock_ticker):
        result = fetch_data()

    assert isinstance(result, pd.DataFrame)
    assert cache_file.exists()
    assert result.isnull().sum().sum() == 0


def test_fetch_data_cache_is_cleaned(tmp_path, synthetic_ohlcv, monkeypatch):
    cache_file = tmp_path / "usdbrl_raw.csv"
    dirty = synthetic_ohlcv.copy()
    dirty.iloc[5] = None  # inject NaN
    dirty.to_csv(cache_file)

    import src.data_fetcher as mod
    monkeypatch.setattr(mod, "CACHE_PATH", cache_file)

    result = fetch_data()
    assert result.isnull().sum().sum() == 0
