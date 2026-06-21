import pandas as pd
import numpy as np
import pytest
from src.features import add_features, FEATURE_COLS


def test_output_has_all_feature_columns(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    for col in FEATURE_COLS:
        assert col in result.columns, f"Feature ausente: {col}"


def test_output_has_target_column(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    assert "target" in result.columns


def test_target_is_binary(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    assert set(result["target"].unique()).issubset({0, 1})


def test_no_nan_in_output(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    assert result.isnull().sum().sum() == 0, "NaNs encontrados no output"


def test_no_lookahead_bias(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    # target na linha i depende do Close[i+1], que é removido junto com a última linha
    # verificar que o último índice do result não é o mesmo que o do input
    assert result.index[-1] < synthetic_ohlcv.index[-1]


def test_output_smaller_than_input(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    # indicadores com janela de 50 dias + remoção da última linha (sem target)
    assert len(result) < len(synthetic_ohlcv)


def test_feature_cols_matches_constant(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    for col in FEATURE_COLS:
        assert col in result.columns
