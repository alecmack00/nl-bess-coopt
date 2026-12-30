"""TenneT imbalance regulation-state classifier, spread forecaster, and scenario generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from src.data.feature_pipeline import IMBALANCE_FEATURE_COLS
from src.forecasting.da_price_model import _to_feature_frame
from src.utils.config_parser import ForecastConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

CANONICAL_REG_STATES: tuple[int, ...] = (-1, 0, 1, 2)


@dataclass(frozen=True)
class PriceScenarios:
    """Discrete price scenarios for Stochastic MPC over a horizon of T PTUs."""

    da_prices: np.ndarray  # shape: (S, T)
    shortage_prices: np.ndarray  # shape: (S, T)
    surplus_prices: np.ndarray  # shape: (S, T)
    probabilities: np.ndarray  # shape: (S,), sums to 1.0


def _scenario_weights_and_levels(n_scenarios: int) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric probability weights and quantile levels in [0.10, 0.90]."""
    if n_scenarios < 1:
        raise ValueError(f"n_scenarios must be >= 1, got {n_scenarios}.")
    if n_scenarios == 1:
        return np.array([1.0], dtype=np.float64), np.array([0.50], dtype=np.float64)
    if n_scenarios == 5:
        return (
            np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float64),
            np.array([0.10, 0.30, 0.50, 0.70, 0.90], dtype=np.float64),
        )
    levels = np.linspace(0.10, 0.90, n_scenarios, dtype=np.float64)
    # Tent-shaped weights peaking at the median scenario, normalized to 1.0
    raw_weights = 1.0 - np.abs(levels - 0.50) * 1.5
    raw_weights = np.clip(raw_weights, 0.15, None)
    weights = raw_weights / np.sum(raw_weights)
    return weights, levels


def _interpolate_quantile(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    level: float,
) -> np.ndarray:
    """Piecewise-linear interpolation across (q10, q50, q90) for a quantile level."""
    if level <= 0.50:
        frac = np.clip((level - 0.10) / 0.40, 0.0, 1.0)
        return q10 + frac * (q50 - q10)
    frac = np.clip((level - 0.50) / 0.40, 0.0, 1.0)
    return q50 + frac * (q90 - q50)


class ImbalanceRegimeForecaster:
    """Predicts TenneT regulation-state probabilities and imbalance spread quantiles."""

    def __init__(
        self,
        config: ForecastConfig,
        feature_cols: list[str] | None = None,
        quick: bool = False,
    ) -> None:
        self.config = config
        self.feature_cols = list(feature_cols or IMBALANCE_FEATURE_COLS)
        self.quick = quick
        self.quantiles = sorted(config.quantiles)
        if len(self.quantiles) != 3:
            raise ValueError(
                f"ImbalanceRegimeForecaster expects 3 quantiles, got {self.quantiles}."
            )
        self.classifier_: lgb.LGBMClassifier | None = None
        self.seen_states_: list[int] = []
        self.constant_state_: int | None = None
        self.spread_models_: dict[float, lgb.LGBMRegressor] = {}
        self.is_fitted_ = False

    def _lgbm_kwargs(self) -> dict[str, Any]:
        params = self.config.lgbm_params.model_dump()
        if self.quick:
            params["n_estimators"] = self.config.quick_n_estimators
        return params

    def fit(
        self,
        train_df: pl.DataFrame | pd.DataFrame,
        reg_state_col: str = "regulation_state",
        spread_col: str = "imb_spread",
    ) -> ImbalanceRegimeForecaster:
        """Fit multiclass regulation-state classifier and imbalance spread quantile models."""
        x_train = _to_feature_frame(train_df, self.feature_cols)
        y_state = (
            train_df[reg_state_col].to_numpy().astype(np.int64)
            if isinstance(train_df, pl.DataFrame)
            else np.asarray(train_df[reg_state_col], dtype=np.int64)
        )
        y_spread = (
            train_df[spread_col].to_numpy().astype(np.float64)
            if isinstance(train_df, pl.DataFrame)
            else np.asarray(train_df[spread_col], dtype=np.float64)
        )

        # 1. Multiclass regulation-state classifier (safe against missing classes)
        unique_states = sorted(int(s) for s in np.unique(y_state))
        self.seen_states_ = unique_states
        lgb_params = self._lgbm_kwargs()

        if len(unique_states) == 1:
            self.classifier_ = None
            self.constant_state_ = unique_states[0]
        else:
            self.constant_state_ = None
            state_to_idx = {state: idx for idx, state in enumerate(unique_states)}
            y_encoded = np.array(
                [state_to_idx[int(s)] for s in y_state], dtype=np.int64
            )
            if len(unique_states) == 2:
                clf = lgb.LGBMClassifier(
                    objective="binary",
                    class_weight="balanced",
                    n_jobs=1,
                    verbose=-1,
                    **lgb_params,
                )
            else:
                clf = lgb.LGBMClassifier(
                    objective="multiclass",
                    num_class=len(unique_states),
                    class_weight="balanced",
                    n_jobs=1,
                    verbose=-1,
                    **lgb_params,
                )
            clf.fit(x_train, y_encoded)
            self.classifier_ = clf

        # 2. Imbalance spread quantile regressors (q10, q50, q90)
        self.spread_models_.clear()
        for q in self.quantiles:
            reg = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_jobs=1,
                verbose=-1,
                **lgb_params,
            )
            reg.fit(x_train, y_spread)
            self.spread_models_[q] = reg

        self.is_fitted_ = True
        logger.info(
            "Fitted ImbalanceRegimeForecaster (quick=%s, seen_states=%s)",
            self.quick,
            self.seen_states_,
        )
        return self

    def predict(
        self,
        df: pl.DataFrame | pd.DataFrame | np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Predict canonical regulation-state probabilities and non-crossing spread quantiles."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before calling predict.")

        x = _to_feature_frame(df, self.feature_cols)
        n_rows = len(x)

        # Canonical 4-column probability matrix for states (-1, 0, 1, 2)
        state_probs = np.zeros((n_rows, len(CANONICAL_REG_STATES)), dtype=np.float64)
        canonical_index = {state: idx for idx, state in enumerate(CANONICAL_REG_STATES)}

        if self.constant_state_ is not None:
            col_idx = canonical_index[self.constant_state_]
            state_probs[:, col_idx] = 1.0
        elif self.classifier_ is not None:
            raw_probs = np.asarray(self.classifier_.predict_proba(x), dtype=np.float64)
            if raw_probs.ndim == 1:
                raw_probs = np.column_stack([1.0 - raw_probs, raw_probs])
            for local_idx, state in enumerate(self.seen_states_):
                if state in canonical_index:
                    state_probs[:, canonical_index[state]] = raw_probs[:, local_idx]
            row_sums = state_probs.sum(axis=1, keepdims=True)
            state_probs = np.divide(
                state_probs,
                np.where(row_sums > 0.0, row_sums, 1.0),
            )

        pred_state_idx = np.argmax(state_probs, axis=1)
        pred_state = np.array(
            [CANONICAL_REG_STATES[idx] for idx in pred_state_idx], dtype=np.int64
        )

        spread_raw = np.column_stack(
            [self.spread_models_[q].predict(x) for q in self.quantiles]
        )
        spread_sorted = np.sort(spread_raw, axis=1)

        return {
            "state_probs": state_probs,
            "pred_state": pred_state,
            "spread_q10": spread_sorted[:, 0],
            "spread_q50": spread_sorted[:, 1],
            "spread_q90": spread_sorted[:, 2],
        }

    @staticmethod
    def generate_scenarios(
        da_preds: dict[str, np.ndarray],
        imb_preds: dict[str, np.ndarray],
        n_scenarios: int = 5,
        horizon_decay: float | None = None,
    ) -> PriceScenarios:
        """Build S discrete price scenarios incorporating dual-pricing risk P(state==2).

        Guarantees:
        - `probabilities` sum to 1.0.
        - `shortage_prices >= surplus_prices` for every scenario and PTU.
        """
        da_lo = np.asarray(da_preds.get("q10_cal", da_preds["q10"]), dtype=np.float64)
        da_mid = np.asarray(da_preds["q50"], dtype=np.float64)
        da_hi = np.asarray(da_preds.get("q90_cal", da_preds["q90"]), dtype=np.float64)

        sp_lo = np.asarray(imb_preds["spread_q10"], dtype=np.float64)
        sp_mid = np.asarray(imb_preds["spread_q50"], dtype=np.float64)
        sp_hi = np.asarray(imb_preds["spread_q90"], dtype=np.float64)
        state_probs = np.asarray(imb_preds["state_probs"], dtype=np.float64)

        horizon = da_mid.size
        if state_probs.shape != (horizon, len(CANONICAL_REG_STATES)):
            raise ValueError(
                f"Expected state_probs shape ({horizon}, 4), got {state_probs.shape}."
            )

        if horizon_decay is not None:
            decay = np.power(float(horizon_decay), np.arange(horizon, dtype=np.float64))
            sp_lo = sp_lo * decay
            sp_mid = sp_mid * decay
            sp_hi = sp_hi * decay

        weights, levels = _scenario_weights_and_levels(n_scenarios)
        p_down = np.clip(state_probs[:, 0], 0.0, 1.0)
        p_up = np.clip(state_probs[:, 2], 0.0, 1.0)
        p_dual = np.clip(state_probs[:, 3], 0.0, 1.0)
        # Asymmetric dual-pricing and regime-uncertainty wedge:
        # strictly preserves shortage_prices >= surplus_prices everywhere.
        spread_width = np.maximum(sp_hi - sp_lo, 20.0)
        up_wedge = p_dual * (0.60 * spread_width + 20.0) + (1.0 - p_down) * 12.0
        down_wedge = p_dual * (0.45 * spread_width + 10.0) + (1.0 - p_up) * 12.0

        da_mat = np.empty((n_scenarios, horizon), dtype=np.float64)
        shortage_mat = np.empty((n_scenarios, horizon), dtype=np.float64)
        surplus_mat = np.empty((n_scenarios, horizon), dtype=np.float64)

        for s_idx, level in enumerate(levels):
            da_s = _interpolate_quantile(da_lo, da_mid, da_hi, float(level))
            spread_s = _interpolate_quantile(sp_lo, sp_mid, sp_hi, float(level))
            mid_imb_s = da_s + spread_s
            da_mat[s_idx] = da_s
            shortage_mat[s_idx] = mid_imb_s + up_wedge
            surplus_mat[s_idx] = mid_imb_s - down_wedge

        return PriceScenarios(
            da_prices=da_mat,
            shortage_prices=shortage_mat,
            surplus_prices=surplus_mat,
            probabilities=weights,
        )

    def save(self, path: str | Path) -> Path:
        """Persist fitted imbalance forecaster via joblib."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dest)
        logger.info("Saved ImbalanceRegimeForecaster to %s", dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> ImbalanceRegimeForecaster:
        """Load a persisted ImbalanceRegimeForecaster from disk."""
        obj: Any = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}.")
        return obj
