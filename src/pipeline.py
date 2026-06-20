"""
End-to-end prediction pipeline.

This module wires the four architectural layers (Section 3.4) together into a
single callable workflow that mirrors the Sequence Diagram of Section 3.10:

    User input -> DataModule -> ProcessingModule -> ModelModule -> results

It is consumed by both the command-line runner (``main.py``) and the Plotly Dash
dashboard (Presentation Layer).
"""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

import config
from src.data.data_fetcher import StockDataFetcher
from src.model.evaluator import PredictionEvaluator
from src.model.lstm_model import LSTMModel
from src.processing.preprocessor import DataPreprocessor

logger = logging.getLogger(__name__)


def _future_forecast(
    model: LSTMModel,
    last_window: np.ndarray,
    target_scaler,
    feature_scaler,
    close_idx: int,
    horizon: int,
) -> np.ndarray:
    """Recursively forecast ``horizon`` future Close prices.

    The most recent ``look_back`` feature window is rolled forward one step at a
    time. At each step the network predicts the next (scaled) Close, which is
    written back into the Close position of the window so the next prediction can
    build on it. Non-target features are held at their latest observed values --
    an accepted simplification for short-horizon forecasting (Section 3.5.2).
    """
    window = last_window.copy()
    preds_real: list[float] = []

    close_min = feature_scaler.data_min_[close_idx]
    close_range = feature_scaler.data_max_[close_idx] - close_min or 1.0

    for _ in range(horizon):
        x = window.reshape(1, window.shape[0], window.shape[1])
        pred_scaled = float(model.predict(x).flatten()[0])
        # Target scaler -> real price.
        real_price = float(
            target_scaler.inverse_transform([[pred_scaled]])[0][0]
        )
        preds_real.append(real_price)

        # Build the next feature row: copy last row, replace the Close position
        # with the prediction re-expressed in the feature scaler's space.
        next_row = window[-1].copy()
        next_row[close_idx] = (real_price - close_min) / close_range
        window = np.vstack([window[1:], next_row])

    return np.asarray(preds_real)


def run_pipeline(
    ticker: str = config.DEFAULT_TICKER,
    start_date: str = config.DEFAULT_START_DATE,
    end_date: str = config.DEFAULT_END_DATE,
    forecast_horizon: int = config.FORECAST_HORIZON,
    epochs: int | None = None,
    force_retrain: bool = False,
) -> dict:
    """Execute the full fetch -> preprocess -> train -> predict workflow.

    Returns
    -------
    dict
        Keys: ``ticker, metrics, test_dates, y_actual, y_pred, future_dates,
        future_pred, indicators_tail, predictions_csv, backend``.
    """
    # --- Data Layer -------------------------------------------------------- #
    fetcher = StockDataFetcher(ticker, start_date, end_date)
    raw = fetcher.fetch_data()
    fetcher.save_raw_data(raw)
    ticker = fetcher.ticker  # normalised (upper-cased)

    # --- Processing Layer -------------------------------------------------- #
    pre = DataPreprocessor(raw, look_back=config.LOOK_BACK)
    prepared = pre.prepare(train_split=config.TRAIN_SPLIT)
    pre.save_features(ticker, start_date, end_date)

    X_train, y_train = prepared["X_train"], prepared["y_train"]
    X_test, y_test = prepared["X_test"], prepared["y_test"]
    target_scaler = prepared["scaler"]
    feature_scaler = prepared["feature_scaler"]
    feature_columns = prepared["feature_columns"]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(
            "Not enough data to build train/test sequences. "
            "Use a longer date range or smaller LOOK_BACK."
        )

    # --- Model Layer ------------------------------------------------------- #
    model = LSTMModel(epochs=epochs or config.EPOCHS)
    model_file = str(config.model_path(ticker))
    scaler_file = str(config.scaler_path(ticker))

    if config.model_path(ticker).exists() and not force_retrain:
        logger.info("Loading cached model for %s", ticker)
        model.load_model(model_file)
    else:
        model.build_model((X_train.shape[1], X_train.shape[2]))
        model.train(X_train, y_train)
        model.save_model(model_file, scaler=target_scaler, scaler_path=scaler_file)

    # --- Prediction & Evaluation (Algorithm 3.7.3) ------------------------ #
    y_pred_scaled = model.predict(X_test)
    y_pred = target_scaler.inverse_transform(y_pred_scaled).flatten()
    y_actual = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    evaluator = PredictionEvaluator(y_actual, y_pred)
    metrics = evaluator.generate_report()

    # --- Future forecast --------------------------------------------------- #
    close_idx = feature_columns.index(config.TARGET_COLUMN)
    last_window = X_test[-1]
    future_pred = _future_forecast(
        model, last_window, target_scaler, feature_scaler, close_idx,
        forecast_horizon,
    )
    last_date = pre.df.index[-1]
    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1), periods=forecast_horizon
    )

    # --- Persist predictions (Section 3.6) -------------------------------- #
    test_dates = prepared["dates_test"]
    results_df = pd.DataFrame(
        {
            "Date": list(test_dates) + list(future_dates),
            "Actual_Close": list(y_actual) + [np.nan] * forecast_horizon,
            "Predicted_Close": list(y_pred) + list(future_pred),
        }
    )
    date_str = dt.date.today().strftime("%Y-%m-%d")
    preds_path = str(config.predictions_path(ticker, date_str))
    results_df.to_csv(preds_path, index=False)
    logger.info("Saved predictions to %s", preds_path)

    from src.processing.indicators import BACKEND, INDICATOR_COLUMNS

    return {
        "ticker": ticker,
        "metrics": metrics,
        "test_dates": list(test_dates),
        "y_actual": y_actual,
        "y_pred": y_pred,
        "future_dates": list(future_dates),
        "future_pred": future_pred,
        "indicators_tail": pre.df[INDICATOR_COLUMNS].tail(10),
        "predictions_csv": preds_path,
        "backend": BACKEND,
    }


__all__ = ["run_pipeline"]
