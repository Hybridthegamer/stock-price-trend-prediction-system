"""
Unit tests for the data-processing, indicator and evaluation components.

These tests run on synthetic data and deliberately avoid TensorFlow so they can
execute quickly in any environment (continuous-integration friendly). The LSTM
model itself is exercised separately through ``main.py`` on real data.
"""

import numpy as np
import pandas as pd
import pytest

from src.processing.indicators import INDICATOR_COLUMNS, add_technical_indicators
from src.processing.preprocessor import DataPreprocessor
from src.model.evaluator import PredictionEvaluator


@pytest.fixture
def synthetic_ohlcv() -> pd.DataFrame:
    """A 400-day synthetic OHLCV series with a gentle upward trend + noise."""
    rng = np.random.default_rng(42)
    n = 400
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 + np.cumsum(rng.normal(0.1, 1.0, n))
    high = close + rng.uniform(0.1, 2.0, n)
    low = close - rng.uniform(0.1, 2.0, n)
    open_ = close + rng.normal(0, 1.0, n)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close,
         "Volume": volume},
        index=pd.Index(dates, name="Date"),
    )


def test_indicators_added(synthetic_ohlcv):
    enriched = add_technical_indicators(synthetic_ohlcv)
    for col in INDICATOR_COLUMNS:
        assert col in enriched.columns, f"missing indicator {col}"
    # At least ten indicators required by FR-3.
    assert len(INDICATOR_COLUMNS) >= 10


def test_preprocessor_sequences_shape(synthetic_ohlcv):
    pre = DataPreprocessor(synthetic_ohlcv, look_back=30)
    prepared = pre.prepare(train_split=0.8)
    X_train = prepared["X_train"]
    # 3-D tensor [samples, look_back, features]
    assert X_train.ndim == 3
    assert X_train.shape[1] == 30
    assert X_train.shape[2] == len(prepared["feature_columns"])
    # Train/test split adds up.
    assert len(prepared["X_train"]) > 0
    assert len(prepared["X_test"]) > 0
    # Scaled targets lie within the MinMax range [0, 1].
    assert prepared["y_train"].min() >= -1e-6
    assert prepared["y_train"].max() <= 1 + 1e-6


def test_evaluator_metrics():
    actual = np.array([100.0, 102.0, 101.0, 105.0, 107.0])
    pred = np.array([99.0, 103.0, 100.0, 104.0, 108.0])
    ev = PredictionEvaluator(actual, pred)
    report = ev.generate_report()
    assert report["MAE"] == pytest.approx(1.0, abs=1e-6)
    assert report["RMSE"] >= report["MAE"]  # RMSE always >= MAE
    assert 0 <= report["MAPE"] <= 100
    assert "Directional_Accuracy" in report


def test_evaluator_perfect_prediction():
    actual = np.array([10.0, 20.0, 30.0])
    ev = PredictionEvaluator(actual, actual.copy())
    report = ev.generate_report()
    assert report["MAE"] == 0.0
    assert report["RMSE"] == 0.0
    assert report["MAPE"] == 0.0
