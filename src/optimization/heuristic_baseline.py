"""Rule-based Day-Ahead arbitrage heuristic baseline strategy."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.optimization.battery_model import BatteryPhysics
from src.utils.config_parser import BatteryConfig, OptimizerConfig


@dataclass(frozen=True)
class DispatchPlan:
    """Solved horizon dispatch plan returned by deterministic and heuristic optimizers."""

    p_da_mw: np.ndarray
    p_chg_mw: np.ndarray
    p_dis_mw: np.ndarray
    soc_mwh: np.ndarray  # length T + 1 (includes initial SoC at index 0)
    solver_ms: float
    status: str = "optimal"


class HeuristicStrategy:
    """Charges during lowest-k forecasted DA PTUs and discharges during highest-k PTUs."""

    def __init__(
        self,
        battery_config: BatteryConfig,
        optimizer_config: OptimizerConfig,
    ) -> None:
        self.battery_config = battery_config
        self.optimizer_config = optimizer_config
        self.physics = BatteryPhysics(battery_config)

    def plan_day(
        self,
        da_forecast_prices: np.ndarray,
        init_soc_mwh: float | None = None,
    ) -> DispatchPlan:
        """Build a feasible Day-Ahead-only dispatch schedule (`P_phys == P_DA`)."""
        t0 = time.perf_counter()
        prices = np.asarray(da_forecast_prices, dtype=np.float64).ravel()
        horizon = prices.size
        if horizon == 0:
            raise ValueError("da_forecast_prices must be non-empty.")

        k_chg = min(self.optimizer_config.heuristic_charge_ptus, horizon // 2)
        k_dis = min(self.optimizer_config.heuristic_discharge_ptus, horizon - k_chg)

        order = np.argsort(prices, kind="mergesort")
        charge_indices = set(order[:k_chg].tolist())
        discharge_indices = set(order[horizon - k_dis :].tolist()) - charge_indices

        state = self.physics.initial_state(soc_mwh=init_soc_mwh)
        p_chg = np.zeros(horizon, dtype=np.float64)
        p_dis = np.zeros(horizon, dtype=np.float64)
        soc = np.empty(horizon + 1, dtype=np.float64)
        soc[0] = state.soc_mwh

        for t in range(horizon):
            req_chg = self.battery_config.power_mw if t in charge_indices else 0.0
            req_dis = self.battery_config.power_mw if t in discharge_indices else 0.0
            state, act_chg, act_dis, _ = self.physics.step(state, req_chg, req_dis)
            p_chg[t] = act_chg
            p_dis[t] = act_dis
            soc[t + 1] = state.soc_mwh

        p_da = p_dis - p_chg
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DispatchPlan(
            p_da_mw=p_da,
            p_chg_mw=p_chg,
            p_dis_mw=p_dis,
            soc_mwh=soc,
            solver_ms=elapsed_ms,
            status="heuristic",
        )
