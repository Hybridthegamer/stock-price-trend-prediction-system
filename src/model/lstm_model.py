"""
Model Layer -- Section 3.4.3 and Algorithm 3.7.2 (LSTM Model Training).

The :class:`LSTMModel` wraps a stacked Long Short-Term Memory network built with
TensorFlow/Keras. The architecture follows the specification exactly:

    LSTM(128, return_sequences=True) -> Dropout(0.2)
    LSTM(64,  return_sequences=False) -> Dropout(0.2)
    Dense(1)

compiled with the Adam optimiser and Mean Squared Error loss, and trained with
an EarlyStopping callback (patience = 10).
"""

from __future__ import annotations

import logging

import joblib
import numpy as np

import config

logger = logging.getLogger(__name__)


class LSTMModel:
    """Stacked LSTM regressor for next-step Close-price prediction.

    Attributes
    ----------
    units : list[int]
        Number of units in each stacked LSTM layer (default ``[128, 64]``).
    dropout : float
        Dropout rate applied after each LSTM layer.
    epochs, batch_size : int
        Training hyper-parameters.
    model : keras.Sequential
        The underlying Keras model (created by :meth:`build_model`).
    """

    def __init__(
        self,
        units: list[int] | None = None,
        dropout: float = config.DROPOUT_RATE,
        epochs: int = config.EPOCHS,
        batch_size: int = config.BATCH_SIZE,
    ) -> None:
        self.units = units or list(config.LSTM_UNITS)
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None  # built lazily once the input shape is known

    # ------------------------------------------------------------------ #
    # Algorithm 3.7.2 -- Steps 1-5
    # ------------------------------------------------------------------ #
    def build_model(self, input_shape: tuple[int, int]) -> None:
        """Construct and compile the stacked LSTM (Steps 1-5).

        Parameters
        ----------
        input_shape : tuple
            ``(look_back, n_features)`` of a single input sequence.
        """
        # Imported lazily so the rest of the system (data/processing) does not
        # require TensorFlow to be installed.
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.models import Sequential

        model = Sequential(name="stock_lstm")
        # Step 2: first LSTM layer (128 units, return_sequences=True) + Dropout.
        model.add(
            LSTM(self.units[0], return_sequences=True, input_shape=input_shape)
        )
        model.add(Dropout(self.dropout))
        # Step 3: second LSTM layer (64 units, return_sequences=False) + Dropout.
        model.add(LSTM(self.units[1], return_sequences=False))
        model.add(Dropout(self.dropout))
        # Step 4: Dense output layer (single predicted price).
        model.add(Dense(1))
        # Step 5: compile with Adam optimiser and MSE loss.
        model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])

        self.model = model
        logger.info("Built LSTM model with input_shape=%s", input_shape)

    # ------------------------------------------------------------------ #
    # Algorithm 3.7.2 -- Step 6
    # ------------------------------------------------------------------ #
    def train(self, X_train: np.ndarray, y_train: np.ndarray, validation_split: float = 0.1):
        """Fit the model with an EarlyStopping callback (Step 6)."""
        from tensorflow.keras.callbacks import EarlyStopping

        if self.model is None:
            self.build_model((X_train.shape[1], X_train.shape[2]))

        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        )
        logger.info(
            "Training LSTM: epochs=%d batch_size=%d samples=%d",
            self.epochs, self.batch_size, len(X_train),
        )
        history = self.model.fit(
            X_train, y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=1,
        )
        return history

    # ------------------------------------------------------------------ #
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Return scaled predictions for the input sequences."""
        if self.model is None:
            raise RuntimeError("Model not built/trained or loaded.")
        return self.model.predict(X_test, verbose=0)

    # ------------------------------------------------------------------ #
    # Algorithm 3.7.2 -- Step 7
    # ------------------------------------------------------------------ #
    def save_model(self, path: str, scaler=None, scaler_path: str | None = None) -> None:
        """Persist model weights (``.h5``) and, optionally, the scaler (Step 7)."""
        if self.model is None:
            raise RuntimeError("No model to save.")
        self.model.save(path)
        logger.info("Saved LSTM model to %s", path)
        if scaler is not None and scaler_path is not None:
            joblib.dump(scaler, scaler_path)
            logger.info("Saved scaler to %s", scaler_path)

    # ------------------------------------------------------------------ #
    def load_model(self, path: str) -> None:
        """Load a previously trained model from disk for inference."""
        from tensorflow.keras.models import load_model as keras_load_model

        self.model = keras_load_model(path)
        logger.info("Loaded LSTM model from %s", path)


__all__ = ["LSTMModel"]
