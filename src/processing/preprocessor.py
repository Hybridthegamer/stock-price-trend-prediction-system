"""
Processing Layer -- Section 3.4.2 and Algorithm 3.7.1 (Data Pre-Processing).

The :class:`DataPreprocessor` cleans the raw OHLCV data, computes the technical
indicators, scales the features with Min-Max normalisation and converts the
resulting feature matrix into the 3-D ``[samples, look_back, features]`` tensor
required by the LSTM model (Section 3.4.2).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config
from src.processing.indicators import INDICATOR_COLUMNS, add_technical_indicators

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Clean, engineer, scale and window the stock data for the LSTM.

    Attributes
    ----------
    df : pandas.DataFrame
        The working DataFrame (raw OHLCV on input, enriched with indicators
        after :meth:`compute_indicators`).
    look_back : int
        Length of the sliding window (number of past time-steps per sample).
    scaler : sklearn.preprocessing.MinMaxScaler
        Scaler fitted on the target ``Close`` price; used to inverse-transform
        model predictions back into real price units (Algorithm 3.7.3, Step 2).
    feature_scaler : sklearn.preprocessing.MinMaxScaler
        Scaler fitted on the full feature matrix fed to the network.
    """

    def __init__(self, df: pd.DataFrame, look_back: int = config.LOOK_BACK) -> None:
        self.df = df.copy()
        self.look_back = look_back
        self.scaler = MinMaxScaler(feature_range=(0, 1))          # target (Close)
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))  # all features
        self.feature_columns: list[str] = []

    # ------------------------------------------------------------------ #
    # Algorithm 3.7.1 -- Step 1
    # ------------------------------------------------------------------ #
    def clean_data(self) -> pd.DataFrame:
        """Remove null rows and coerce numeric types (Step 1)."""
        before = len(self.df)
        self.df = self.df.apply(pd.to_numeric, errors="coerce")
        # Forward/back fill small gaps then drop any remaining nulls.
        self.df = self.df.ffill().bfill().dropna()
        logger.info("clean_data: %d -> %d rows after null removal", before, len(self.df))
        return self.df

    # ------------------------------------------------------------------ #
    # Algorithm 3.7.1 -- Steps 2 & 3
    # ------------------------------------------------------------------ #
    def compute_indicators(self) -> pd.DataFrame:
        """Compute technical indicators and concatenate them (Steps 2-3)."""
        self.df = add_technical_indicators(self.df)
        # Indicators introduce leading NaNs (warm-up window) -> drop them.
        self.df = self.df.dropna().copy()
        # Feature set = OHLCV + all engineered indicators.
        self.feature_columns = config.OHLCV_COLUMNS + INDICATOR_COLUMNS
        logger.info(
            "compute_indicators: %d features over %d rows",
            len(self.feature_columns), len(self.df),
        )
        return self.df

    # ------------------------------------------------------------------ #
    # Algorithm 3.7.1 -- Step 4
    # ------------------------------------------------------------------ #
    def scale_features(self) -> np.ndarray:
        """Min-Max scale the feature matrix and fit the target scaler (Step 4).

        Returns
        -------
        numpy.ndarray
            The scaled feature matrix of shape ``[n_rows, n_features]``.
        """
        if not self.feature_columns:
            raise RuntimeError("Call compute_indicators() before scale_features().")

        feature_matrix = self.df[self.feature_columns].values
        scaled = self.feature_scaler.fit_transform(feature_matrix)

        # Fit the dedicated target scaler on Close so predictions can be
        # inverse-transformed independently of the other features.
        self.scaler.fit(self.df[[config.TARGET_COLUMN]].values)
        logger.info("scale_features: scaled matrix shape %s", scaled.shape)
        return scaled

    # ------------------------------------------------------------------ #
    # Algorithm 3.7.1 -- Step 5 & 6
    # ------------------------------------------------------------------ #
    def create_sequences(self, scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Build sliding-window sequences (Steps 5-6).

        For each ``i`` from ``look_back`` to ``len(scaled)`` the previous
        ``look_back`` rows form one input sequence and the (scaled) ``Close`` of
        row ``i`` is the target.

        Returns
        -------
        (X, y) : tuple of numpy.ndarray
            ``X`` with shape ``[samples, look_back, features]`` and ``y`` with
            shape ``[samples]`` (scaled Close prices in [0, 1]).
        """
        close_idx = self.feature_columns.index(config.TARGET_COLUMN)
        # Re-scale Close with the target scaler so y is consistent with inverse.
        close_scaled = self.scaler.transform(
            self.df[[config.TARGET_COLUMN]].values
        ).flatten()

        X, y = [], []
        for i in range(self.look_back, len(scaled)):
            X.append(scaled[i - self.look_back:i, :])
            y.append(close_scaled[i])

        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        logger.info("create_sequences: X=%s, y=%s", X_arr.shape, y_arr.shape)
        return X_arr, y_arr

    # ------------------------------------------------------------------ #
    # Convenience orchestrator returning train/test splits.
    # ------------------------------------------------------------------ #
    def prepare(self, train_split: float = config.TRAIN_SPLIT):
        """Run the full pre-processing pipeline and split into train/test.

        Returns
        -------
        dict with keys ``X_train, y_train, X_test, y_test, dates_test`` plus the
        fitted ``scaler`` and ``feature_scaler``.
        """
        self.clean_data()
        self.compute_indicators()
        scaled = self.scale_features()
        X, y = self.create_sequences(scaled)

        split = int(len(X) * train_split)
        # Dates aligned to each target (offset by look_back).
        target_dates = self.df.index[self.look_back:]

        return {
            "X_train": X[:split],
            "y_train": y[:split],
            "X_test": X[split:],
            "y_test": y[split:],
            "dates_test": target_dates[split:],
            "scaler": self.scaler,
            "feature_scaler": self.feature_scaler,
            "feature_columns": self.feature_columns,
        }

    # ------------------------------------------------------------------ #
    def save_features(self, ticker: str, start: str, end: str) -> str:
        """Persist the engineered feature DataFrame (Section 3.6)."""
        path = config.features_path(ticker, start, end)
        self.df.to_csv(path)
        logger.info("Saved processed features to %s", path)
        return str(path)


__all__ = ["DataPreprocessor"]
