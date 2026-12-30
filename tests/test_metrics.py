"""Unit tests for Mark-to-Market equity, Sortino guard, Dual-Oracle dominance, and State-2 recall."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.backtest.metrics import (
    compute_forecast_kpis,
    compute_mtm_equity,
    compute_trading_kpis,
)
from src.backtest.settlement import compute_series_settlement
from src.data.synthetic_market import generate_synthetic_market_data
from src.optimization.milp_baseline import DeterministicDAMILP, PerfectForesightOracle
from src.utils.config_parser import AppConfig


def test_mtm_drawdown_does_not_penalize_charging_inventory(
    app_config: AppConfig,
) -> None:
    """Charging 4 MWh at 100 EUR/MWh creates -400 EUR cashflow but ~0 EUR MtM drawdown."""
    start = datetime(2025, 11, 1, 0, 0, tzinfo=UTC)
    ts = [start + timedelta(minutes=15 * i) for i in range(4)]
    dates = [t.date() for t in ts]

    # Battery starts at E_init = 10 MWh, charges 1 MWh/PTU at 100 EUR/MWh (0 deg for clarity)
    soc = np.array([11.0, 12.0, 13.0, 14.0])
    net_pnl = np.array([-100.0, -100.0, -100.0, -100.0])
    price_da = np.array([100.0, 100.0, 100.0, 100.0])
    cum_cash = np.cumsum(net_pnl)
    mtm = compute_mtm_equity(
        cum_cash_pnl_eur=cum_cash,
        soc_mwh=soc,
        price_da=price_da,
        soc_init_mwh=app_config.battery.soc_init_mwh,
    )
    assert np.allclose(mtm, 0.0, atol=1e-9)

    dispatch_df = pl.DataFrame(
        {
            "timestamp_utc": pl.Series(ts, dtype=pl.Datetime("us", "UTC")),
            "delivery_date_local": dates,
            "price_da": price_da,
            "soc_mwh": soc,
            "p_dis_mw": np.zeros(4),
            "net_pnl_eur": net_pnl,
            "mtm_equity_eur": mtm,
        }
    )
    kpis = compute_trading_kpis(
        dispatch_df=dispatch_df,
        battery_config=app_config.battery,
        da_oracle_pnl_eur=1000.0,
        full_oracle_pnl_eur=5000.0,
        avg_solver_ms=5.0,
    )
    # Cashflow drawdown would be 400 EUR, but MtM drawdown is strictly 0 EUR
    assert kpis["max_drawdown_eur"] == pytest.approx(0.0)


def test_sortino_low_sample_guard(app_config: AppConfig) -> None:
    """Sortino returns NaN when <5 negative MtM days occur, and finite float when >=5."""
    start = datetime(2025, 11, 1, 0, 0, tzinfo=UTC)

    def _make_daily_df(daily_pnls: list[float]) -> pl.DataFrame:
        n_days = len(daily_pnls)
        ts = [start + timedelta(days=d) for d in range(n_days)]
        dates = [t.date() for t in ts]
        net_pnl = np.array(daily_pnls, dtype=np.float64)
        mtm = np.cumsum(net_pnl)
        return pl.DataFrame(
            {
                "timestamp_utc": pl.Series(ts, dtype=pl.Datetime("us", "UTC")),
                "delivery_date_local": dates,
                "price_da": np.full(n_days, 100.0),
                "soc_mwh": np.full(n_days, app_config.battery.soc_init_mwh),
                "p_dis_mw": np.full(n_days, 2.0),
                "net_pnl_eur": net_pnl,
                "mtm_equity_eur": mtm,
            }
        )

    # Only 2 negative days -> Sortino must be NaN
    few_neg = _make_daily_df([200.0, -50.0, 150.0, 180.0, -30.0, 210.0, 190.0])
    kpi_few = compute_trading_kpis(
        few_neg, app_config.battery, 1000.0, 2000.0, avg_solver_ms=1.0
    )
    assert math.isnan(kpi_few["daily_sortino"])

    # 5 negative days -> Sortino must be a finite number
    five_neg = _make_daily_df(
        [200.0, -50.0, 150.0, -40.0, -30.0, 210.0, -20.0, 180.0, -10.0, 220.0]
    )
    kpi_five = compute_trading_kpis(
        five_neg, app_config.battery, 1000.0, 2000.0, avg_solver_ms=1.0
    )
    assert not math.isnan(kpi_five["daily_sortino"])
    assert kpi_five["daily_sortino"] > 0.0


def test_dual_oracle_dominance_invariant(app_config: AppConfig) -> None:
    """Verify Full_CoOpt_Oracle >= DA_Perfect_Foresight_Oracle >= Deterministic_DA_MILP."""
    df = generate_synthetic_market_data(n_days=2, seed=42).head(96)
    realized_da = df["price_da"].to_numpy()
    surp = df["price_surplus"].to_numpy()
    short = df["price_shortage"].to_numpy()

    # Noisy forecast for Deterministic_DA_MILP
    rng = np.random.default_rng(7)
    fcst_da = realized_da + rng.normal(0.0, 12.0, size=realized_da.size)

    cfg = app_config.battery
    opt = app_config.optimizer
    det_plan = DeterministicDAMILP(cfg, opt).solve(
        fcst_da, init_soc_mwh=cfg.soc_init_mwh
    )
    da_oracle_plan = DeterministicDAMILP(cfg, opt).solve(
        realized_da, init_soc_mwh=cfg.soc_init_mwh
    )
    full_oracle_plan = PerfectForesightOracle(cfg, opt).solve(
        realized_da, surp, short, init_soc_mwh=cfg.soc_init_mwh
    )

    def _realized_pnl(plan) -> float:
        return float(
            np.sum(
                compute_series_settlement(
                    plan.p_da_mw,
                    plan.p_chg_mw,
                    plan.p_dis_mw,
                    realized_da,
                    surp,
                    short,
                    cfg.degradation_cost_eur_per_mwh,
                    cfg.dt_hours,
                )["net_pnl_eur"]
            )
        )

    det_pnl = _realized_pnl(det_plan)
    da_oracle_pnl = _realized_pnl(da_oracle_plan)
    full_oracle_pnl = _realized_pnl(full_oracle_plan)

    assert full_oracle_pnl >= da_oracle_pnl - 1e-4
    assert da_oracle_pnl >= det_pnl - 1e-4


def test_forecast_kpis_computes_state_2_recall_and_band_width() -> None:
    """compute_forecast_kpis reports accurate State-2 recall and CQR band width."""
    y_da = np.array([80.0, 90.0, 100.0, 110.0])
    da_preds = {
        "q10": np.array([70.0, 80.0, 90.0, 100.0]),
        "q50": np.array([80.0, 90.0, 100.0, 110.0]),
        "q90": np.array([90.0, 100.0, 110.0, 120.0]),
        "q10_cal": np.array([65.0, 75.0, 85.0, 95.0]),
        "q90_cal": np.array([95.0, 105.0, 115.0, 125.0]),
    }
    y_reg = np.array([-1, 0, 2, 2])
    imb_preds = {
        "pred_state": np.array([-1, 0, 2, 1]),
        "state_probs": np.array(
            [
                [0.8, 0.1, 0.05, 0.05],
                [0.1, 0.7, 0.1, 0.1],
                [0.1, 0.1, 0.2, 0.6],
                [0.1, 0.1, 0.5, 0.3],
            ]
        ),
    }
    kpis = compute_forecast_kpis(y_da, da_preds, y_reg, imb_preds)
    assert kpis["reg_state_2_recall"] == pytest.approx(0.5)
    assert kpis["cqr_band_width_eur_mwh"] == pytest.approx(30.0)
    assert kpis["conformal_coverage_pct"] == pytest.approx(100.0)
