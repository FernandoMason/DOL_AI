import numpy as np
import pytest
from src.features import add_features, FEATURE_COLS
from src.model import train_and_evaluate


@pytest.fixture
def featured_df(synthetic_ohlcv):
    return add_features(synthetic_ohlcv)


def test_returns_five_elements(featured_df):
    result = train_and_evaluate(featured_df)
    assert len(result) == 5


def test_predictions_are_binary(featured_df):
    _, _, _, y_pred, _ = train_and_evaluate(featured_df)
    assert set(np.unique(y_pred)).issubset({0, 1})


def test_test_size_is_20_percent(featured_df):
    _, X_test, _, _, _ = train_and_evaluate(featured_df)
    expected_size = int(len(featured_df) * 0.2)
    assert abs(len(X_test) - expected_size) <= 2


def test_metrics_keys_present(featured_df):
    _, _, _, _, metrics = train_and_evaluate(featured_df)
    required_keys = [
        "cv_accuracy_mean", "cv_accuracy_std", "test_accuracy",
        "precision", "recall", "f1", "feature_importance", "report"
    ]
    for key in required_keys:
        assert key in metrics, f"Métrica ausente: {key}"


def test_cv_accuracy_in_valid_range(featured_df):
    _, _, _, _, metrics = train_and_evaluate(featured_df)
    assert 0.0 <= metrics["cv_accuracy_mean"] <= 1.0
    assert metrics["cv_accuracy_std"] >= 0.0


def test_feature_importance_covers_all_features(featured_df):
    _, _, _, _, metrics = train_and_evaluate(featured_df)
    for col in FEATURE_COLS:
        assert col in metrics["feature_importance"]


def test_predictions_length_matches_test_set(featured_df):
    _, X_test, _, y_pred, _ = train_and_evaluate(featured_df)
    assert len(y_pred) == len(X_test)
