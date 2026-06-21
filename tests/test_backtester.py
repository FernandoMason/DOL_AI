import numpy as np
import pandas as pd
import pytest
from src.features import add_features
from src.model import train_and_evaluate
from src.backtester import run_backtest


@pytest.fixture
def backtest_inputs(synthetic_ohlcv):
    df_feat = add_features(synthetic_ohlcv)
    _, X_test, _, y_pred, _ = train_and_evaluate(df_feat)
    split_idx = int(len(df_feat) * 0.8)
    df_test = df_feat.iloc[split_idx:]
    return df_test, y_pred


def test_returns_required_keys(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    required = ["total_return", "bh_total_return", "win_rate", "max_drawdown",
                "sharpe_ratio", "n_trades", "equity_curve", "df"]
    for key in required:
        assert key in result, f"Chave ausente: {key}"


def test_equity_curve_columns(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    assert "strategy_equity" in result["equity_curve"].columns
    assert "bh_equity" in result["equity_curve"].columns


def test_equity_starts_at_one(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    assert result["equity_curve"]["strategy_equity"].iloc[0] == pytest.approx(1.0)
    assert result["equity_curve"]["bh_equity"].iloc[0] == pytest.approx(1.0)


def test_win_rate_between_zero_and_one(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    assert 0.0 <= result["win_rate"] <= 1.0


def test_max_drawdown_is_negative_or_zero(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    assert result["max_drawdown"] <= 0.0


def test_cost_reduces_return(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result_no_cost = run_backtest(df_test, y_pred, cost_per_trade=0.0)
    result_with_cost = run_backtest(df_test, y_pred, cost_per_trade=0.01)
    assert result_no_cost["total_return"] >= result_with_cost["total_return"]


def test_all_predictions_stay_out_returns_zero(synthetic_ohlcv):
    df_feat = add_features(synthetic_ohlcv)
    split_idx = int(len(df_feat) * 0.8)
    df_test = df_feat.iloc[split_idx:]
    all_out = np.zeros(len(df_test), dtype=int)
    result = run_backtest(df_test, all_out)
    assert result["total_return"] == 0.0
    assert result["n_trades"] == 0
