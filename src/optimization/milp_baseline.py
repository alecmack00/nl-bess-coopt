"""Exact HiGHS MILP baselines: Deterministic Day-Ahead MILP and Perfect Foresight Oracle."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from src.optimization.heuristic_baseline import DispatchPlan
from src.utils.config_parser import BatteryConfig, OptimizerConfig


def _build_sparse_matrix(
    rows: list[int],
    cols: list[int],
    vals: list[float],
    n_rows: int,
    n_cols: int,
) -> csc_matrix:
    return csc_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.float64)


class DeterministicDAMILP:
    """Exact Day-Ahead arbitrage MILP solved via open-source HiGHS."""

    def __init__(
        self,
        battery_config: BatteryConfig,
        optimizer_config: OptimizerConfig,
    ) -> None:
        self.battery_config = battery_config
        self.optimizer_config = optimizer_config

    def solve(
        self,
        da_prices: np.ndarray,
        init_soc_mwh: float | None = None,
        remaining_discharge_mwh: float | None = None,
    ) -> DispatchPlan:
        """Solve deterministic DA-only dispatch maximizing revenue minus degradation."""
        t0 = time.perf_counter()
        prices = np.asarray(da_prices, dtype=np.float64).ravel()
        horizon = prices.size
        if horizon == 0:
            raise ValueError("da_prices must be non-empty.")

        cfg = self.battery_config
        dt = cfg.dt_hours
        p_max = cfg.power_mw
        soc_0 = cfg.soc_init_mwh if init_soc_mwh is None else float(init_soc_mwh)
        soc_0 = min(max(soc_0, cfg.soc_min_mwh), cfg.soc_max_mwh)

        # Variables: [p_chg (T), p_dis (T), z (T), soc (T)]
        n_vars = 4 * horizon
        off_chg = 0
        off_dis = horizon
        off_z = 2 * horizon
        off_soc = 3 * horizon

        c = np.zeros(n_vars, dtype=np.float64)
        c[off_chg : off_chg + horizon] = (
            prices + cfg.degradation_cost_eur_per_mwh
        ) * dt
        c[off_dis : off_dis + horizon] = (
            -prices + cfg.degradation_cost_eur_per_mwh
        ) * dt

        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.zeros(n_vars, dtype=np.float64)
        lb[off_chg : off_chg + horizon] = 0.0
        ub[off_chg : off_chg + horizon] = p_max
        lb[off_dis : off_dis + horizon] = 0.0
        ub[off_dis : off_dis + horizon] = p_max
        lb[off_z : off_z + horizon] = 0.0
        ub[off_z : off_z + horizon] = 1.0
        lb[off_soc : off_soc + horizon] = cfg.soc_min_mwh
        ub[off_soc : off_soc + horizon] = cfg.soc_max_mwh

        integrality = np.zeros(n_vars, dtype=np.int8)
        integrality[off_z : off_z + horizon] = 1

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        con_lb: list[float] = []
        con_ub: list[float] = []
        row_idx = 0

        # 1. Binary charge/discharge exclusivity
        for t in range(horizon):
            # p_chg[t] + P_max * z[t] <= P_max
            rows.extend([row_idx, row_idx])
            cols.extend([off_chg + t, off_z + t])
            vals.extend([1.0, p_max])
            con_lb.append(-np.inf)
            con_ub.append(p_max)
            row_idx += 1

            # p_dis[t] - P_max * z[t] <= 0
            rows.extend([row_idx, row_idx])
            cols.extend([off_dis + t, off_z + t])
            vals.extend([1.0, -p_max])
            con_lb.append(-np.inf)
            con_ub.append(0.0)
            row_idx += 1

        # 2. SoC transition equalities
        inv_eta_dis = 1.0 / cfg.eta_discharge
        for t in range(horizon):
            rows.extend([row_idx, row_idx, row_idx])
            cols.extend([off_soc + t, off_chg + t, off_dis + t])
            vals.extend([1.0, -cfg.eta_charge * dt, inv_eta_dis * dt])
            if t == 0:
                con_lb.append(soc_0)
                con_ub.append(soc_0)
            else:
                rows.append(row_idx)
                cols.append(off_soc + t - 1)
                vals.append(-1.0)
                con_lb.append(0.0)
                con_ub.append(0.0)
            row_idx += 1

        # 3. Daily discharge cycle cap per 96-PTU block
        full_day_mwh = cfg.max_daily_cycles * cfg.usable_capacity_mwh
        n_blocks = (horizon + 95) // 96
        for block in range(n_blocks):
            start_t = block * 96
            end_t = min((block + 1) * 96, horizon)
            cap_mwh = (
                full_day_mwh
                if (block > 0 or remaining_discharge_mwh is None)
                else max(0.0, float(remaining_discharge_mwh))
            )
            for t in range(start_t, end_t):
                rows.append(row_idx)
                cols.append(off_dis + t)
                vals.append(dt)
            con_lb.append(-np.inf)
            con_ub.append(cap_mwh)
            row_idx += 1

        a_mat = _build_sparse_matrix(rows, cols, vals, row_idx, n_vars)
        result = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, con_lb, con_ub),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not result.success or result.x is None:
            raise RuntimeError(f"DeterministicDAMILP failed to solve: {result.message}")

        x = result.x
        p_chg = np.clip(x[off_chg : off_chg + horizon], 0.0, p_max)
        p_dis = np.clip(x[off_dis : off_dis + horizon], 0.0, p_max)
        soc = np.concatenate([[soc_0], x[off_soc : off_soc + horizon]])
        p_da = p_dis - p_chg

        return DispatchPlan(
            p_da_mw=p_da,
            p_chg_mw=p_chg,
            p_dis_mw=p_dis,
            soc_mwh=soc,
            solver_ms=elapsed_ms,
            status="optimal",
        )


class PerfectForesightOracle:
    """Theoretical upper-bound co-optimization MILP over realized DA + Imbalance prices."""

    def __init__(
        self,
        battery_config: BatteryConfig,
        optimizer_config: OptimizerConfig,
    ) -> None:
        self.battery_config = battery_config
        self.optimizer_config = optimizer_config

    def solve(
        self,
        price_da: np.ndarray,
        price_surplus: np.ndarray,
        price_shortage: np.ndarray,
        init_soc_mwh: float | None = None,
        remaining_discharge_mwh: float | None = None,
    ) -> DispatchPlan:
        """Solve exact DA + Imbalance co-optimization MILP under TenneT dual pricing."""
        t0 = time.perf_counter()
        da = np.asarray(price_da, dtype=np.float64).ravel()
        surp = np.asarray(price_surplus, dtype=np.float64).ravel()
        short = np.asarray(price_shortage, dtype=np.float64).ravel()
        horizon = da.size
        if not (da.shape == surp.shape == short.shape) or horizon == 0:
            raise ValueError("Price arrays must be non-empty and have identical shape.")

        cfg = self.battery_config
        dt = cfg.dt_hours
        p_max = cfg.power_mw
        max_imb_mw = self.optimizer_config.max_imbalance_fraction * p_max
        soc_0 = cfg.soc_init_mwh if init_soc_mwh is None else float(init_soc_mwh)
        soc_0 = min(max(soc_0, cfg.soc_min_mwh), cfg.soc_max_mwh)

        # Variables: [p_chg, p_dis, z, soc, p_da, delta_pos, delta_neg] each of length T
        n_vars = 7 * horizon
        off_chg = 0
        off_dis = horizon
        off_z = 2 * horizon
        off_soc = 3 * horizon
        off_da = 4 * horizon
        off_dpos = 5 * horizon
        off_dneg = 6 * horizon

        eps_tie = 1e-6
        c = np.zeros(n_vars, dtype=np.float64)
        c[off_chg : off_chg + horizon] = cfg.degradation_cost_eur_per_mwh * dt
        c[off_dis : off_dis + horizon] = cfg.degradation_cost_eur_per_mwh * dt
        c[off_da : off_da + horizon] = -da * dt
        c[off_dpos : off_dpos + horizon] = (-surp + eps_tie) * dt
        c[off_dneg : off_dneg + horizon] = (short + eps_tie) * dt

        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.zeros(n_vars, dtype=np.float64)
        lb[off_chg : off_chg + horizon] = 0.0
        ub[off_chg : off_chg + horizon] = p_max
        lb[off_dis : off_dis + horizon] = 0.0
        ub[off_dis : off_dis + horizon] = p_max
        lb[off_z : off_z + horizon] = 0.0
        ub[off_z : off_z + horizon] = 1.0
        lb[off_soc : off_soc + horizon] = cfg.soc_min_mwh
        ub[off_soc : off_soc + horizon] = cfg.soc_max_mwh
        lb[off_da : off_da + horizon] = -p_max
        ub[off_da : off_da + horizon] = p_max
        lb[off_dpos : off_dpos + horizon] = 0.0
        ub[off_dpos : off_dpos + horizon] = max_imb_mw
        lb[off_dneg : off_dneg + horizon] = 0.0
        ub[off_dneg : off_dneg + horizon] = max_imb_mw

        integrality = np.zeros(n_vars, dtype=np.int8)
        integrality[off_z : off_z + horizon] = 1

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        con_lb: list[float] = []
        con_ub: list[float] = []
        row_idx = 0

        # 1. Binary charge/discharge exclusivity
        for t in range(horizon):
            rows.extend([row_idx, row_idx])
            cols.extend([off_chg + t, off_z + t])
            vals.extend([1.0, p_max])
            con_lb.append(-np.inf)
            con_ub.append(p_max)
            row_idx += 1

            rows.extend([row_idx, row_idx])
            cols.extend([off_dis + t, off_z + t])
            vals.extend([1.0, -p_max])
            con_lb.append(-np.inf)
            con_ub.append(0.0)
            row_idx += 1

        # 2. SoC transition equalities
        inv_eta_dis = 1.0 / cfg.eta_discharge
        for t in range(horizon):
            rows.extend([row_idx, row_idx, row_idx])
            cols.extend([off_soc + t, off_chg + t, off_dis + t])
            vals.extend([1.0, -cfg.eta_charge * dt, inv_eta_dis * dt])
            if t == 0:
                con_lb.append(soc_0)
                con_ub.append(soc_0)
            else:
                rows.append(row_idx)
                cols.append(off_soc + t - 1)
                vals.append(-1.0)
                con_lb.append(0.0)
                con_ub.append(0.0)
            row_idx += 1

        # 3. Physical-to-DA imbalance linking: (p_dis - p_chg) - p_da - dpos + dneg == 0
        for t in range(horizon):
            rows.extend([row_idx, row_idx, row_idx, row_idx, row_idx])
            cols.extend(
                [off_dis + t, off_chg + t, off_da + t, off_dpos + t, off_dneg + t]
            )
            vals.extend([1.0, -1.0, -1.0, -1.0, 1.0])
            con_lb.append(0.0)
            con_ub.append(0.0)
            row_idx += 1

        # 4. Daily discharge cycle cap per 96-PTU block
        full_day_mwh = cfg.max_daily_cycles * cfg.usable_capacity_mwh
        n_blocks = (horizon + 95) // 96
        for block in range(n_blocks):
            start_t = block * 96
            end_t = min((block + 1) * 96, horizon)
            cap_mwh = (
                full_day_mwh
                if (block > 0 or remaining_discharge_mwh is None)
                else max(0.0, float(remaining_discharge_mwh))
            )
            for t in range(start_t, end_t):
                rows.append(row_idx)
                cols.append(off_dis + t)
                vals.append(dt)
            con_lb.append(-np.inf)
            con_ub.append(cap_mwh)
            row_idx += 1

        a_mat = _build_sparse_matrix(rows, cols, vals, row_idx, n_vars)
        result = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, con_lb, con_ub),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not result.success or result.x is None:
            raise RuntimeError(
                f"PerfectForesightOracle failed to solve: {result.message}"
            )

        x = result.x
        p_chg = np.clip(x[off_chg : off_chg + horizon], 0.0, p_max)
        p_dis = np.clip(x[off_dis : off_dis + horizon], 0.0, p_max)
        soc = np.concatenate([[soc_0], x[off_soc : off_soc + horizon]])
        p_da = np.clip(x[off_da : off_da + horizon], -p_max, p_max)

        return DispatchPlan(
            p_da_mw=p_da,
            p_chg_mw=p_chg,
            p_dis_mw=p_dis,
            soc_mwh=soc,
            solver_ms=elapsed_ms,
            status="optimal",
        )
