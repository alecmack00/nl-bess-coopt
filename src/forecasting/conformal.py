"""Split Conformalized Quantile Regression (CQR) calibrator."""

from __future__ import annotations

import math

import numpy as np


class SplitConformalQuantileCalibrator:
    """Distribution-free split conformal calibrator for quantile prediction intervals."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
        self.alpha = float(alpha)
        self.q_hat_: float | None = None

    def fit(
        self,
        y_val: np.ndarray,
        q_lo_val: np.ndarray,
        q_hi_val: np.ndarray,
    ) -> SplitConformalQuantileCalibrator:
        """Fit finite-sample conformal adjustment strictly on validation predictions.

        Computes nonconformity scores `E_i = max(q_lo_i - y_i, y_i - q_hi_i)`
        and sets `q_hat_` to the `ceil((n + 1) * (1 - alpha)) / n` empirical quantile.
        """
        y = np.asarray(y_val, dtype=np.float64).ravel()
        lo = np.asarray(q_lo_val, dtype=np.float64).ravel()
        hi = np.asarray(q_hi_val, dtype=np.float64).ravel()

        if not (y.shape == lo.shape == hi.shape):
            raise ValueError("y_val, q_lo_val, and q_hi_val must have identical shape.")
        n = y.size
        if n == 0:
            raise ValueError("Validation set must be non-empty.")

        scores = np.maximum(lo - y, y - hi)
        level = min(math.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0)
        self.q_hat_ = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_intervals(
        self,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply conformal margin `q_hat_` to raw lower and upper quantile forecasts."""
        if self.q_hat_ is None:
            raise RuntimeError(
                "Calibrator must be fitted before calling predict_intervals."
            )
        lo = np.asarray(q_lo, dtype=np.float64) - self.q_hat_
        hi = np.asarray(q_hi, dtype=np.float64) + self.q_hat_
        # Guard against inversion if q_hat_ is negative on over-wide raw intervals
        mid = 0.5 * (lo + hi)
        inverted = lo > hi
        if np.any(inverted):
            lo = np.where(inverted, mid, lo)
            hi = np.where(inverted, mid, hi)
        return lo, hi

    @staticmethod
    def empirical_coverage(
        y_true: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> float:
        """Return fraction of targets falling within `[lo, hi]`."""
        y = np.asarray(y_true, dtype=np.float64).ravel()
        lower = np.asarray(lo, dtype=np.float64).ravel()
        upper = np.asarray(hi, dtype=np.float64).ravel()
        if not (y.shape == lower.shape == upper.shape) or y.size == 0:
            raise ValueError("Inputs must be non-empty arrays of identical shape.")
        inside = (y >= lower) & (y <= upper)
        return float(np.mean(inside))
