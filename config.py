"""
Central configuration for the Stock Price Trend Prediction System.

All tunable parameters, file-path conventions, and model hyper-parameters are
defined here so that the rest of the codebase remains free of magic numbers.
The values reflect the design specifications given in Chapter 3 of the project
report (System Analysis and Design).
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Project directory layout (file-based data store -- Section 3.6 Data Design)
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"            # {TICKER}_{START}_{END}_raw.csv
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # {TICKER}_{START}_{END}_features.csv
PREDICTIONS_DIR = DATA_DIR / "predictions"   # {TICKER}_{DATE}_predictions.csv
MODELS_DIR = BASE_DIR / "models"             # {TICKER}_lstm_model.h5 / _scaler.pkl

for _directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, PREDICTIONS_DIR, MODELS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Data acquisition defaults (Data Layer -- Section 3.4.1)
# --------------------------------------------------------------------------- #
DEFAULT_TICKER = "AAPL"
DEFAULT_START_DATE = "2015-01-01"
DEFAULT_END_DATE = "2023-12-31"

# OHLCV columns expected from the Yahoo Finance (yfinance) API.
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
TARGET_COLUMN = "Close"

# --------------------------------------------------------------------------- #
# Sequence / model hyper-parameters (Algorithm Design -- Section 3.7)
# --------------------------------------------------------------------------- #
LOOK_BACK = 60          # time-steps fed into the LSTM (sliding window length)
TRAIN_SPLIT = 0.80      # 80% train / 20% test (Section 3.4.2)

# Stacked-LSTM architecture exactly as specified in Section 3.7.2.
LSTM_UNITS = [128, 64]  # first layer 128 (return_sequences), second layer 64
DROPOUT_RATE = 0.20
EPOCHS = 100
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 10
FORECAST_HORIZON = 30   # default number of future trading days to predict

# --------------------------------------------------------------------------- #
# File naming helpers (Section 3.6)
# --------------------------------------------------------------------------- #

def raw_data_path(ticker: str, start: str, end: str) -> Path:
    return RAW_DATA_DIR / f"{ticker}_{start}_{end}_raw.csv"


def features_path(ticker: str, start: str, end: str) -> Path:
    return PROCESSED_DATA_DIR / f"{ticker}_{start}_{end}_features.csv"


def model_path(ticker: str) -> Path:
    return MODELS_DIR / f"{ticker}_lstm_model.h5"


def scaler_path(ticker: str) -> Path:
    return MODELS_DIR / f"{ticker}_scaler.pkl"


def feature_scaler_path(ticker: str) -> Path:
    return MODELS_DIR / f"{ticker}_feature_scaler.pkl"


def predictions_path(ticker: str, date_str: str) -> Path:
    return PREDICTIONS_DIR / f"{ticker}_{date_str}_predictions.csv"
