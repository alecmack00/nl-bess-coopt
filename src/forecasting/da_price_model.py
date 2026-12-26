"""Multi-quantile LightGBM Day-Ahead electricity price forecaster with CQR."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from src.data.feature_pipeline import DA_FEATURE_COLS
from src.forecasting.conformal import SplitConformalQuantileCalibrator
from src.utils.config_parser import ForecastConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _to_feature_frame(
    data: pl.DataFrame | pd.DataFrame | np.ndarray,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Convert Polars, Pandas, or NumPy inputs to a named Pandas DataFrame."""
    if isinstance(data, pl.DataFrame):
        return data.select(feature_cols).to_pandas()
    if isinstance(data, pd.DataFrame):
        return data[feature_cols].copy()
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(feature_cols):
        raise ValueError(
            f"Expected 2D array with {len(feature_cols)} columns, got shape {arr.shape}."
        )
    return pd.DataFrame(arr, columns=feature_cols)


class DayAheadQuantileForecaster:
    """LightGBM multi-quantile forecaster (q10, q50, q90) with split conformal calibration."""

    def __init__(
        self,
        config: ForecastConfig,
        feature_cols: list[str] | None = None,
        quick: bool = False,
    ) -> None:
        self.config = config
        self.feature_cols = list(feature_cols or DA_FEATURE_COLS)
        self.quick = quick
        self.quantiles = sorted(config.quantiles)
        if len(self.quantiles) != 3:
            raise ValueError(
                f"DayAheadQuantileForecaster expects 3 quantiles, got {self.quantiles}."
            )
        self.models_: dict[float, lgb.LGBMRegressor] = {}
        self.calibrator_ = SplitConformalQuantileCalibrator(
            alpha=config.conformal_alpha
        )
        self.is_fitted_ = False

    def _build_regressor(self, alpha: float) -> lgb.LGBMRegressor:
        params = self.config.lgbm_params.model_dump()
        if self.quick:
            params["n_estimators"] = self.config.quick_n_estimators
        return lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_jobs=1,
            verbose=-1,
            **params,
        )

    def fit(
        self,
        train_df: pl.DataFrame | pd.DataFrame,
        val_df: pl.DataFrame | pd.DataFrame,
        target_col: str = "price_da",
    ) -> DayAheadQuantileForecaster:
        """Train quantile models on Train split and calibrate CQR strictly on Val split."""
        x_train = _to_feature_frame(train_df, self.feature_cols)
        y_train = (
            train_df[target_col].to_numpy()
            if isinstance(train_df, pl.DataFrame)
            else np.asarray(train_df[target_col], dtype=np.float64)
        )

        self.models_.clear()
        for q in self.quantiles:
            model = self._build_regressor(alpha=q)
            model.fit(x_train, y_train)
            self.models_[q] = model

        # Strictly calibrate conformal bounds on the held-out Validation split
        val_raw = self.predict_raw(val_df)
        y_val = (
            val_df[target_col].to_numpy()
            if isinstance(val_df, pl.DataFrame)
            else np.asarray(val_df[target_col], dtype=np.float64)
        )
        self.calibrator_.fit(
            y_val=y_val,
            q_lo_val=val_raw["q10"],
            q_hi_val=val_raw["q90"],
        )
        self.is_fitted_ = True

        val_lo_cal, val_hi_cal = self.calibrator_.predict_intervals(
            val_raw["q10"], val_raw["q90"]
        )
        val_cov = self.calibrator_.empirical_coverage(y_val, val_lo_cal, val_hi_cal)
        logger.info(
            "Fitted DayAheadQuantileForecaster (quick=%s, q_hat=%.3f, val_coverage=%.3f)",
            self.quick,
            self.calibrator_.q_hat_,
            val_cov,
        )
        return self

    def predict_raw(
        self,
        df: pl.DataFrame | pd.DataFrame | np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Predict non-crossing raw quantiles q10, q50, q90."""
        if not self.models_:
            raise RuntimeError("Model must be fitted before calling predict_raw.")
        x = _to_feature_frame(df, self.feature_cols)
        raw_matrix = np.column_stack(
            [self.models_[q].predict(x) for q in self.quantiles]
        )
        sorted_matrix = np.sort(raw_matrix, axis=1)
        return {
            "q10": sorted_matrix[:, 0],
            "q50": sorted_matrix[:, 1],
            "q90": sorted_matrix[:, 2],
        }

    def predict(
        self,
        df: pl.DataFrame | pd.DataFrame | np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Predict raw and conformally calibrated non-crossing quantiles."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before calling predict.")
        raw = self.predict_raw(df)
        lo_cal, hi_cal = self.calibrator_.predict_intervals(raw["q10"], raw["q90"])
        # Enforce strict ordering q10_cal <= q50 <= q90_cal
        q10_cal = np.minimum(lo_cal, raw["q50"])
        q90_cal = np.maximum(hi_cal, raw["q50"])
        return {
            "q10": raw["q10"],
            "q50": raw["q50"],
            "q90": raw["q90"],
            "q10_cal": q10_cal,
            "q90_cal": q90_cal,
        }

    def save(self, path: str | Path) -> Path:
        """Persist fitted forecaster and conformal calibrator via joblib."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dest)
        logger.info("Saved DayAheadQuantileForecaster to %s", dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> DayAheadQuantileForecaster:
        """Load a persisted DayAheadQuantileForecaster from disk."""
        obj: Any = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}.")
        return obj
