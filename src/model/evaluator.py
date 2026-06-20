"""
Prediction evaluation (Section 3.4.3 and Algorithm 3.7.3).

The :class:`PredictionEvaluator` computes the regression error metrics specified
in the report -- Mean Absolute Error (MAE), Root Mean Square Error (RMSE) and
Mean Absolute Percentage Error (MAPE) -- on the (already inverse-transformed)
actual and predicted price arrays.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class PredictionEvaluator:
    """Compute MAE, RMSE and MAPE for a set of predictions.

    Attributes
    ----------
    y_actual : numpy.ndarray
        Ground-truth Close prices (real units).
    y_predicted : numpy.ndarray
        Model predictions (real units, already inverse-transformed).
    """

    def __init__(self, y_actual: np.ndarray, y_predicted: np.ndarray) -> None:
        self.y_actual = np.asarray(y_actual, dtype=float).flatten()
        self.y_predicted = np.asarray(y_predicted, dtype=float).flatten()
        if self.y_actual.shape != self.y_predicted.shape:
            raise ValueError(
                "y_actual and y_predicted must have the same length: "
                f"{self.y_actual.shape} vs {self.y_predicted.shape}"
            )

    # ------------------------------------------------------------------ #
    def compute_mae(self) -> float:
        """Mean Absolute Error (Algorithm 3.7.3, Step 3)."""
        return float(np.mean(np.abs(self.y_actual - self.y_predicted)))

    def compute_rmse(self) -> float:
        """Root Mean Square Error (Algorithm 3.7.3, Step 4)."""
        return float(np.sqrt(np.mean((self.y_actual - self.y_predicted) ** 2)))

    def compute_mape(self) -> float:
        """Mean Absolute Percentage Error (Algorithm 3.7.3, Step 5)."""
        # Guard against division by zero on any zero-priced rows.
        mask = self.y_actual != 0
        if not np.any(mask):
            return float("nan")
        return float(
            np.mean(
                np.abs(
                    (self.y_actual[mask] - self.y_predicted[mask]) / self.y_actual[mask]
                )
            )
            * 100
        )

    # ------------------------------------------------------------------ #
    def directional_accuracy(self) -> float:
        """Percentage of days the predicted direction matches the actual.

        Directional accuracy is one of the evaluation metrics named in the
        project scope (Section 1.5).
        """
        if len(self.y_actual) < 2:
            return float("nan")
        actual_dir = np.sign(np.diff(self.y_actual))
        pred_dir = np.sign(np.diff(self.y_predicted))
        return float(np.mean(actual_dir == pred_dir) * 100)

    # ------------------------------------------------------------------ #
    def generate_report(self) -> dict:
        """Return all metrics as a dictionary (Algorithm 3.7.3 output)."""
        report = {
            "MAE": round(self.compute_mae(), 4),
            "RMSE": round(self.compute_rmse(), 4),
            "MAPE": round(self.compute_mape(), 4),
            "Directional_Accuracy": round(self.directional_accuracy(), 4),
            "Mean_Price": round(float(np.mean(self.y_actual)), 4),
        }
        # Non-functional requirement (Section 3.3.2): RMSE < 5% of mean price.
        report["RMSE_pct_of_mean"] = round(
            report["RMSE"] / report["Mean_Price"] * 100, 4
        ) if report["Mean_Price"] else float("nan")
        report["meets_accuracy_requirement"] = bool(
            report["RMSE_pct_of_mean"] < 5.0
        )
        logger.info("Evaluation report: %s", report)
        return report


__all__ = ["PredictionEvaluator"]
