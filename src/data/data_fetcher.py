"""
Data Layer -- Section 3.4.1 of the design report.

The :class:`StockDataFetcher` is responsible for acquiring historical OHLCV
(Open, High, Low, Close, Volume) data for a user-specified ticker symbol from
the Yahoo Finance API via the ``yfinance`` library, and for persisting that raw
data locally as a CSV file (Functional Requirement FR-1, Section 3.3.1).
"""

from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

import config

logger = logging.getLogger(__name__)


class StockDataFetcher:
    """Fetch and persist raw historical stock data from Yahoo Finance.

    Attributes
    ----------
    ticker : str
        The stock ticker symbol (e.g. ``"AAPL"``, ``"DANGOTE.LG"``).
    start_date : str
        Start of the historical window in ``YYYY-MM-DD`` format.
    end_date : str
        End of the historical window in ``YYYY-MM-DD`` format.
    """

    def __init__(self, ticker: str, start_date: str, end_date: str) -> None:
        self.ticker = ticker.strip().upper()
        self.start_date = start_date
        self.end_date = end_date
        self._data: pd.DataFrame | None = None

    # ------------------------------------------------------------------ #
    def fetch_data(self) -> pd.DataFrame:
        """Retrieve historical OHLCV data from the Yahoo Finance API.

        Returns
        -------
        pandas.DataFrame
            DataFrame indexed by ``Date`` with the OHLCV columns.

        Raises
        ------
        ValueError
            If the API returns no rows for the requested ticker/date range.
        """
        logger.info(
            "Fetching %s from %s to %s via yfinance",
            self.ticker, self.start_date, self.end_date,
        )
        df = yf.download(
            self.ticker,
            start=self.start_date,
            end=self.end_date,
            progress=False,
            auto_adjust=False,
        )

        if df is None or df.empty:
            raise ValueError(
                f"No data returned for ticker '{self.ticker}' between "
                f"{self.start_date} and {self.end_date}. "
                "Check the symbol and date range."
            )

        # yfinance may return a MultiIndex on the columns when a single ticker
        # is requested; flatten it so downstream code sees plain OHLCV names.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.index.name = "Date"
        # Keep only the columns the system cares about (plus Dividends if any).
        keep = [c for c in config.OHLCV_COLUMNS if c in df.columns]
        self._data = df[keep].copy()
        logger.info("Retrieved %d rows for %s", len(self._data), self.ticker)
        return self._data

    # ------------------------------------------------------------------ #
    def save_raw_data(self, df: pd.DataFrame | None = None) -> str:
        """Persist the raw OHLCV DataFrame to ``data/raw`` as a CSV file.

        Naming convention (Section 3.6): ``{TICKER}_{START}_{END}_raw.csv``.

        Returns
        -------
        str
            The path to the written CSV file.
        """
        if df is None:
            df = self._data
        if df is None:
            raise RuntimeError("No data to save -- call fetch_data() first.")

        path = config.raw_data_path(self.ticker, self.start_date, self.end_date)
        df.to_csv(path)
        logger.info("Saved raw data to %s", path)
        return str(path)


__all__ = ["StockDataFetcher"]
