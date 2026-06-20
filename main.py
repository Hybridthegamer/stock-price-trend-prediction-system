"""
Command-line runner for the Stock Price Trend Prediction System.

Runs the full pipeline (data acquisition -> pre-processing -> LSTM training ->
prediction -> evaluation -> CSV export) headlessly, without the dashboard.
Useful for batch experiments and for the implementation/results discussion in
Chapters 4 and 5.

Examples
--------
    python main.py --ticker AAPL --start 2015-01-01 --end 2023-12-31
    python main.py --ticker MSFT --epochs 50 --horizon 30 --force-retrain
"""

import argparse
import logging

import config
from src.pipeline import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stock Price Trend Prediction System (LSTM)."
    )
    parser.add_argument("--ticker", default=config.DEFAULT_TICKER,
                        help="Stock ticker symbol (e.g. AAPL).")
    parser.add_argument("--start", default=config.DEFAULT_START_DATE,
                        help="Start date YYYY-MM-DD.")
    parser.add_argument("--end", default=config.DEFAULT_END_DATE,
                        help="End date YYYY-MM-DD.")
    parser.add_argument("--horizon", type=int, default=config.FORECAST_HORIZON,
                        help="Number of future trading days to forecast.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS,
                        help="Maximum training epochs.")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Retrain even if a cached model exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_pipeline(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        forecast_horizon=args.horizon,
        epochs=args.epochs,
        force_retrain=args.force_retrain,
    )

    print("\n" + "=" * 60)
    print(f"  RESULTS for {result['ticker']}")
    print("=" * 60)
    for key, value in result["metrics"].items():
        print(f"  {key:<28}: {value}")
    print(f"  Indicator backend           : {result['backend']}")
    print(f"  Predictions saved to        : {result['predictions_csv']}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
