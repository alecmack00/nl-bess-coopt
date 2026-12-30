"""Trading performance (Mark-to-Market) and probabilistic forecast diagnostic KPIs."""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import f1_score

from src.forecasting.conformal import SplitConformalQuantileCalibrator
from src.forecasting.imbalance_model import CANONICAL_REG_STATES
from src.utils.config_parser import BatteryConfig

MIN_NEGATIVE_DAYS_FOR_SORTINO = 5


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute mean pinball (quantile) loss for a target quantile in (0, 1)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    q_hat = np.asarray(y_pred, dtype=np.float64).ravel()
    diff = y - q_hat
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def compute_mtm_equity(
    cum_cash_pnl_eur: np.ndarray,
    soc_mwh: np.ndarray,
    price_da: np.ndarray,
    soc_init_mwh: float,
) -> np.ndarray:
    """Compute Mark-to-Market equity valuing SoC inventory at cleared DA price.

    `MtM_Equity_t = Cumulative_Cash_PnL_t + (E_t - E_init) * price_da_t`
    """
    cum_cash = np.asarray(cum_cash_pnl_eur, dtype=np.float64).ravel()
    soc = np.asarray(soc_mwh, dtype=np.float64).ravel()
    da = np.asarray(price_da, dtype=np.float64).ravel()
    return cum_cash + (soc - float(soc_init_mwh)) * da


def compute_trading_kpis(
    dispatch_df: pl.DataFrame,
    battery_config: BatteryConfig,
    da_oracle_pnl_eur: float,
    full_oracle_pnl_eur: float,
    avg_solver_ms: float,
) -> dict[str, float]:
    """Compute annualized revenue, dual capture rates, MtM Sharpe/Sortino, MtM DD, and cycles."""
    ordered = dispatch_df.sort("timestamp_utc")
    pnl_arr = ordered["net_pnl_eur"].to_numpy().astype(np.float64)
    p_dis_arr = ordered["p_dis_mw"].to_numpy().astype(np.float64)

    n_ptus = pnl_arr.size
    n_days = max(n_ptus / 96.0, 1e-9)
    total_pnl = float(np.sum(pnl_arr))
    annualized_eur_per_mw_yr = (total_pnl / battery_config.power_mw) * (365.0 / n_days)

    da_capture_pct = (
        100.0 * total_pnl / da_oracle_pnl_eur if abs(da_oracle_pnl_eur) > 1e-9 else 0.0
    )
    full_capture_pct = (
        100.0 * total_pnl / full_oracle_pnl_eur
        if abs(full_oracle_pnl_eur) > 1e-9
        else 0.0
    )

    # Mark-to-Market equity prevents battery charging inventory from being misreported as loss
    if "mtm_equity_eur" in ordered.columns:
        mtm_equity = ordered["mtm_equity_eur"].to_numpy().astype(np.float64)
    else:
        cum_cash = np.cumsum(pnl_arr)
        mtm_equity = compute_mtm_equity(
            cum_cash_pnl_eur=cum_cash,
            soc_mwh=ordered["soc_mwh"].to_numpy().astype(np.float64),
            price_da=ordered["price_da"].to_numpy().astype(np.float64),
            soc_init_mwh=battery_config.soc_init_mwh,
        )

    # Daily MtM returns: End-of-Day MtM minus prior End-of-Day MtM (starting from 0.0)
    daily_eod = (
        ordered.with_columns(pl.Series("_mtm_eq", mtm_equity))
        .group_by("delivery_date_local")
        .agg(pl.col("_mtm_eq").last().alias("eod_mtm"))
        .sort("delivery_date_local")
    )
    eod_vals = daily_eod["eod_mtm"].to_numpy().astype(np.float64)
    daily_mtm_pnl = np.diff(np.concatenate([[0.0], eod_vals]))

    if daily_mtm_pnl.size >= 2:
        mean_daily = float(np.mean(daily_mtm_pnl))
        std_daily = float(np.std(daily_mtm_pnl, ddof=1))
        daily_sharpe = (
            (mean_daily / std_daily) * float(np.sqrt(365.0))
            if std_daily > 1e-9
            else 0.0
        )

        # Require at least MIN_NEGATIVE_DAYS_FOR_SORTINO negative MtM days for valid Sortino
        n_neg_days = int(np.sum(daily_mtm_pnl < 0.0))
        if n_neg_days >= MIN_NEGATIVE_DAYS_FOR_SORTINO:
            downside = np.minimum(daily_mtm_pnl, 0.0)
            downside_rms = float(np.sqrt(np.mean(downside**2)))
            daily_sortino = (
                (mean_daily / downside_rms) * float(np.sqrt(365.0))
                if downside_rms > 1e-9
                else float("nan")
            )
        else:
            daily_sortino = float("nan")
    else:
        daily_sharpe = 0.0
        daily_sortino = float("nan")

    # Peak-to-trough Max Drawdown strictly on Mark-to-Market Equity
    running_peak = np.maximum.accumulate(np.concatenate([[0.0], mtm_equity]))[1:]
    drawdowns = running_peak - mtm_equity
    max_drawdown_eur = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0

    total_discharged_mwh = float(np.sum(p_dis_arr) * battery_config.dt_hours)
    avg_daily_cycles = (
        total_discharged_mwh / battery_config.usable_capacity_mwh / n_days
    )

    return {
        "total_net_pnl_eur": round(total_pnl, 2),
        "annualized_eur_per_mw_yr": round(annualized_eur_per_mw_yr, 2),
        "da_oracle_capture_pct": round(da_capture_pct, 2),
        "full_oracle_capture_pct": round(full_capture_pct, 2),
        "daily_sharpe": round(daily_sharpe, 3),
        "daily_sortino": (
            round(daily_sortino, 3) if not np.isnan(daily_sortino) else float("nan")
        ),
        "max_drawdown_eur": round(max_drawdown_eur, 2),
        "avg_daily_cycles": round(avg_daily_cycles, 3),
        "avg_solver_ms": round(float(avg_solver_ms), 3),
    }


def compute_forecast_kpis(
    y_da_true: np.ndarray,
    da_preds: dict[str, np.ndarray],
    y_reg_true: np.ndarray,
    imb_preds: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute DA pinball losses, conformal coverage/width, and imbalance regime KPIs."""
    y_da = np.asarray(y_da_true, dtype=np.float64).ravel()
    p10 = pinball_loss(y_da, da_preds["q10"], 0.10)
    p50 = pinball_loss(y_da, da_preds["q50"], 0.50)
    p90 = pinball_loss(y_da, da_preds["q90"], 0.90)
    mean_pb = (p10 + p50 + p90) / 3.0

    cov_pct = (
        SplitConformalQuantileCalibrator.empirical_coverage(
            y_da, da_preds["q10_cal"], da_preds["q90_cal"]
        )
        * 100.0
    )
    cqr_band_width = float(
        np.mean(
            np.asarray(da_preds["q90_cal"], dtype=np.float64)
            - np.asarray(da_preds["q10_cal"], dtype=np.float64)
        )
    )

    y_reg = np.asarray(y_reg_true, dtype=np.int64).ravel()
    y_pred_reg = np.asarray(imb_preds["pred_state"], dtype=np.int64).ravel()
    probs = np.asarray(imb_preds["state_probs"], dtype=np.float64)

    # Single-class guard so small slices never raise UndefinedMetricWarning
    present_labels = sorted(set(y_reg.tolist()) | set(y_pred_reg.tolist()))
    if len(present_labels) <= 1:
        macro_f1 = 1.0 if np.array_equal(y_reg, y_pred_reg) else 0.0
    else:
        macro_f1 = float(
            f1_score(
                y_reg,
                y_pred_reg,
                labels=present_labels,
                average="macro",
                zero_division=0,
            )
        )

    # State 2 (Dual Pricing) recall
    true_state_2 = y_reg == 2
    n_true_s2 = int(np.sum(true_state_2))
    if n_true_s2 > 0:
        state_2_recall = float(np.sum((y_pred_reg == 2) & true_state_2) / n_true_s2)
    else:
        state_2_recall = 0.0

    # Multiclass Brier score over canonical regulation states (-1, 0, 1, 2)
    state_to_idx = {state: idx for idx, state in enumerate(CANONICAL_REG_STATES)}
    one_hot = np.zeros_like(probs, dtype=np.float64)
    for row_idx, state in enumerate(y_reg):
        col_idx = state_to_idx.get(int(state))
        if col_idx is not None:
            one_hot[row_idx, col_idx] = 1.0
    brier_score = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    return {
        "pinball_loss_q10": round(p10, 4),
        "pinball_loss_q50": round(p50, 4),
        "pinball_loss_q90": round(p90, 4),
        "mean_pinball_loss": round(mean_pb, 4),
        "conformal_coverage_pct": round(cov_pct, 2),
        "cqr_band_width_eur_mwh": round(cqr_band_width, 2),
        "reg_state_macro_f1": round(macro_f1, 4),
        "reg_state_2_recall": round(state_2_recall, 4),
        "reg_state_brier_score": round(brier_score, 4),
    }
