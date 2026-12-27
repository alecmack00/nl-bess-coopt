"""Unit tests for BatteryPhysics, Heuristic, MILP, Oracle, and Stochastic CVaR MPC."""

from __future__ import annotations

import numpy as np
import pytest

from src.backtest.settlement import compute_series_settlement
from src.data.synthetic_market import generate_synthetic_market_data
from src.forecasting.imbalance_model import PriceScenarios
from src.optimization.battery_model import BatteryPhysics
from src.optimization.heuristic_baseline import HeuristicStrategy
from src.optimization.milp_baseline import DeterministicDAMILP, PerfectForesightOracle
from src.optimization.stochastic_mpc import StochasticCoOptMPC
from src.utils.config_parser import AppConfig


def test_battery_physics_enforces_bounds_exclusivity_and_cycle_cap(
    app_config: AppConfig,
) -> None:
    """BatteryPhysics clips power, prevents simultaneous charge/discharge, and enforces cycles."""
    physics = BatteryPhysics(app_config.battery)
    state = physics.initial_state(soc_mwh=10.0)

    # Simultaneous charge=4 MW and discharge=9 MW nets to discharge=5 MW
    next_state, act_chg, act_dis, deg = physics.step(state, p_chg_mw=4.0, p_dis_mw=9.0)
    assert act_chg == pytest.approx(0.0)
    assert act_dis == pytest.approx(5.0)
    expected_soc = 10.0 - (5.0 / 0.94) * 0.25
    assert next_state.soc_mwh == pytest.approx(expected_soc)
    assert deg == pytest.approx(12.0 * 5.0 * 0.25)

    # Attempting to charge above E_max clips cleanly at E_max
    full_state = physics.initial_state(soc_mwh=app_config.battery.soc_max_mwh)
    after_chg, chg_mw, _, _ = physics.step(full_state, p_chg_mw=10.0, p_dis_mw=0.0)
    assert chg_mw == pytest.approx(0.0)
    assert after_chg.soc_mwh <= app_config.battery.soc_max_mwh + 1e-9

    # Daily cycle cap stops further discharge once 2.0 * 16.0 = 32.0 MWh discharged
    s = physics.initial_state(soc_mwh=18.0)
    for _ in range(40):
        # Alternate discharge and recharge to hit daily cycle cap
        s, _, _, _ = physics.step(s, p_chg_mw=0.0, p_dis_mw=10.0)
        s, _, _, _ = physics.step(s, p_chg_mw=10.0, p_dis_mw=0.0)
    assert physics.daily_cycles(s) <= app_config.battery.max_daily_cycles + 1e-6


def test_heuristic_milp_and_oracle_constraints_and_dominance(
    app_config: AppConfig,
) -> None:
    """Verify SoC bounds, exclusivity, cycle cap, and Oracle >= Deterministic MILP."""
    df = generate_synthetic_market_data(n_days=2, seed=42).head(96)
    da = df["price_da"].to_numpy()
    surp = df["price_surplus"].to_numpy()
    short = df["price_shortage"].to_numpy()

    cfg = app_config.battery
    opt = app_config.optimizer
    max_dis_mwh = cfg.max_daily_cycles * cfg.usable_capacity_mwh

    heuristic = HeuristicStrategy(cfg, opt).plan_day(da, init_soc_mwh=cfg.soc_init_mwh)
    det_milp = DeterministicDAMILP(cfg, opt).solve(da, init_soc_mwh=cfg.soc_init_mwh)
    oracle = PerfectForesightOracle(cfg, opt).solve(
        da, surp, short, init_soc_mwh=cfg.soc_init_mwh
    )

    for plan in (heuristic, det_milp, oracle):
        assert np.all(plan.soc_mwh >= cfg.soc_min_mwh - 1e-6)
        assert np.all(plan.soc_mwh <= cfg.soc_max_mwh + 1e-6)
        assert np.all(plan.p_chg_mw * plan.p_dis_mw <= 1e-6)
        assert float(np.sum(plan.p_dis_mw) * cfg.dt_hours) <= max_dis_mwh + 1e-6

    # Oracle respects max_imbalance_fraction
    oracle_delta = (oracle.p_dis_mw - oracle.p_chg_mw) - oracle.p_da_mw
    assert np.all(
        np.abs(oracle_delta) <= opt.max_imbalance_fraction * cfg.power_mw + 1e-5
    )

    # Realized PnL comparison on identical realized prices
    det_pnl = float(
        np.sum(
            compute_series_settlement(
                det_milp.p_da_mw,
                det_milp.p_chg_mw,
                det_milp.p_dis_mw,
                da,
                surp,
                short,
                cfg.degradation_cost_eur_per_mwh,
                cfg.dt_hours,
            )["net_pnl_eur"]
        )
    )
    oracle_pnl = float(
        np.sum(
            compute_series_settlement(
                oracle.p_da_mw,
                oracle.p_chg_mw,
                oracle.p_dis_mw,
                da,
                surp,
                short,
                cfg.degradation_cost_eur_per_mwh,
                cfg.dt_hours,
            )["net_pnl_eur"]
        )
    )
    heur_pnl = float(
        np.sum(
            compute_series_settlement(
                heuristic.p_da_mw,
                heuristic.p_chg_mw,
                heuristic.p_dis_mw,
                da,
                surp,
                short,
                cfg.degradation_cost_eur_per_mwh,
                cfg.dt_hours,
            )["net_pnl_eur"]
        )
    )

    assert oracle_pnl >= det_pnl - 1e-4
    assert det_pnl >= heur_pnl - 1e-4


def test_stochastic_coopt_mpc_solves_and_respects_imbalance_and_cvar(
    app_config: AppConfig,
) -> None:
    """StochasticCoOptMPC solves cleanly in DA-planning and locked-DA rolling modes."""
    df = generate_synthetic_market_data(n_days=2, seed=77).head(96)
    da = df["price_da"].to_numpy()
    horizon = 96

    # Construct 5 scenarios around synthetic DA prices with dual-price wedge
    multipliers = np.array([0.80, 0.90, 1.00, 1.15, 1.35])
    probs = np.array([0.10, 0.20, 0.40, 0.20, 0.10])
    da_mat = np.outer(multipliers, da)
    spreads = np.array([-35.0, -15.0, 5.0, 30.0, 75.0])[:, None]
    wedge = 15.0
    short_mat = da_mat + spreads + wedge
    surp_mat = da_mat + spreads - wedge

    scenarios = PriceScenarios(
        da_prices=da_mat,
        shortage_prices=short_mat,
        surplus_prices=surp_mat,
        probabilities=probs,
    )

    mpc = StochasticCoOptMPC(app_config.battery, app_config.optimizer)
    action_da = mpc.solve_step(
        scenarios=scenarios,
        init_soc_mwh=app_config.battery.soc_init_mwh,
        locked_p_da=None,
    )

    assert action_da.status == "optimal"
    assert action_da.p_da_schedule_mw.shape == (horizon,)
    assert action_da.p_chg_mw * action_da.p_dis_mw <= 1e-6
    assert action_da.cvar_eur <= action_da.expected_revenue_eur + 1e-4
    assert action_da.solver_ms > 0.0

    # Immediate deviation must respect max_imbalance_fraction * P_max
    max_imb_mw = (
        app_config.optimizer.max_imbalance_fraction * app_config.battery.power_mw
    )
    delta_0 = (action_da.p_dis_mw - action_da.p_chg_mw) - action_da.p_da_0_mw
    assert abs(delta_0) <= max_imb_mw + 1e-5

    # Rolling mode with locked P_DA over a shorter remaining horizon (24 PTUs)
    sub_scenarios = PriceScenarios(
        da_prices=da_mat[:, :24],
        shortage_prices=short_mat[:, :24],
        surplus_prices=surp_mat[:, :24],
        probabilities=probs,
    )
    locked = action_da.p_da_schedule_mw[:24]
    action_rt = mpc.solve_step(
        scenarios=sub_scenarios,
        init_soc_mwh=app_config.battery.soc_init_mwh,
        locked_p_da=locked,
    )
    assert action_rt.status == "optimal"
    assert np.allclose(action_rt.p_da_schedule_mw, locked, atol=1e-6)
    assert action_rt.p_chg_mw * action_rt.p_dis_mw <= 1e-6
    delta_rt = (action_rt.p_dis_mw - action_rt.p_chg_mw) - locked[0]
    assert abs(delta_rt) <= max_imb_mw + 1e-5
