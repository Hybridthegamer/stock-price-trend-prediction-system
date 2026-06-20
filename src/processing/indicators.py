"""
Technical-indicator feature engineering (Processing Layer -- Section 3.4.2 /
Section 2.7).

Chapter 3 (FR-3) requires a minimum of ten technical indicators computed with
**TA-Lib**: RSI, MACD, Bollinger Bands, EMA, SMA, ATR, OBV, the Stochastic
Oscillator and CCI.

TA-Lib depends on a native C library that is not always present on a fresh
machine. To keep the system runnable in every environment while still honouring
the specification, this module uses the genuine ``talib`` package when it is
installed and otherwise transparently falls back to a vectorised
pandas/NumPy implementation that reproduces the same indicators. The selected
backend is exposed via :data:`BACKEND` for transparency.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:  # Prefer the specified TA-Lib backend when available.
    import talib  # type: ignore

    BACKEND = "talib"
except Exception:  # pragma: no cover - depends on host environment
    talib = None
    BACKEND = "pandas-fallback"
    logger.warning(
        "TA-Lib not found; using the built-in pandas/NumPy fallback that "
        "reproduces the same indicators. Install TA-Lib for the native backend."
    )


# --------------------------------------------------------------------------- #
# Pure pandas/NumPy implementations (fallback backend)
# --------------------------------------------------------------------------- #
def _sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).mean()


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder's smoothing, matching TA-Lib's RSI definition.
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = _ema(series, fast) - _ema(series, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def _bollinger(series: pd.Series, period: int = 20, nbdev: float = 2.0):
    middle = _sma(series, period)
    std = series.rolling(window=period).std(ddof=0)
    upper = middle + nbdev * std
    lower = middle - nbdev * std
    return upper, middle, lower


def _atr(high, low, close, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


def _stochastic(high, low, close, k_period: int = 14, d_period: int = 3):
    lowest = low.rolling(window=k_period).min()
    highest = high.rolling(window=k_period).max()
    fast_k = 100 * (close - lowest) / (highest - lowest)
    slow_k = fast_k.rolling(window=d_period).mean()      # %K (slow)
    slow_d = slow_k.rolling(window=d_period).mean()      # %D
    return slow_k, slow_d


def _cci(high, low, close, period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3
    sma_tp = tp.rolling(window=period).mean()
    mean_dev = tp.rolling(window=period).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    return (tp - sma_tp) / (0.015 * mean_dev)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append the ten technical indicators required by FR-3 to ``df``.

    Parameters
    ----------
    df : pandas.DataFrame
        OHLCV DataFrame containing at least Open, High, Low, Close, Volume.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with the additional indicator columns:
        ``SMA_20, EMA_20, RSI_14, MACD, MACD_signal, MACD_hist,
        BB_upper, BB_middle, BB_lower, ATR_14, OBV, STOCH_K, STOCH_D, CCI_20``.
    """
    out = df.copy()
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    close = out["Close"].astype(float)
    volume = out["Volume"].astype(float)

    if BACKEND == "talib":
        out["SMA_20"] = talib.SMA(close, timeperiod=20)
        out["EMA_20"] = talib.EMA(close, timeperiod=20)
        out["RSI_14"] = talib.RSI(close, timeperiod=14)
        macd, macd_sig, macd_hist = talib.MACD(
            close, fastperiod=12, slowperiod=26, signalperiod=9
        )
        out["MACD"], out["MACD_signal"], out["MACD_hist"] = macd, macd_sig, macd_hist
        upper, middle, lower = talib.BBANDS(
            close, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0
        )
        out["BB_upper"], out["BB_middle"], out["BB_lower"] = upper, middle, lower
        out["ATR_14"] = talib.ATR(high, low, close, timeperiod=14)
        out["OBV"] = talib.OBV(close, volume)
        slowk, slowd = talib.STOCH(
            high, low, close,
            fastk_period=14, slowk_period=3, slowk_matype=0,
            slowd_period=3, slowd_matype=0,
        )
        out["STOCH_K"], out["STOCH_D"] = slowk, slowd
        out["CCI_20"] = talib.CCI(high, low, close, timeperiod=20)
    else:
        out["SMA_20"] = _sma(close, 20)
        out["EMA_20"] = _ema(close, 20)
        out["RSI_14"] = _rsi(close, 14)
        macd, macd_sig, macd_hist = _macd(close)
        out["MACD"], out["MACD_signal"], out["MACD_hist"] = macd, macd_sig, macd_hist
        upper, middle, lower = _bollinger(close, 20, 2.0)
        out["BB_upper"], out["BB_middle"], out["BB_lower"] = upper, middle, lower
        out["ATR_14"] = _atr(high, low, close, 14)
        out["OBV"] = _obv(close, volume)
        slowk, slowd = _stochastic(high, low, close, 14, 3)
        out["STOCH_K"], out["STOCH_D"] = slowk, slowd
        out["CCI_20"] = _cci(high, low, close, 20)

    return out


# The engineered feature columns produced above (used by the preprocessor).
INDICATOR_COLUMNS = [
    "SMA_20", "EMA_20", "RSI_14",
    "MACD", "MACD_signal", "MACD_hist",
    "BB_upper", "BB_middle", "BB_lower",
    "ATR_14", "OBV", "STOCH_K", "STOCH_D", "CCI_20",
]

__all__ = ["add_technical_indicators", "INDICATOR_COLUMNS", "BACKEND"]
