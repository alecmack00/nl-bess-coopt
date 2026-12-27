"""Rolling-horizon Stochastic Co-Optimization MPC with Rockafellar-Uryasev CVaR."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from src.forecasting.imbalance_model import PriceScenarios
from src.utils.config_parser import BatteryConfig, OptimizerConfig


@dataclass(frozen=True)
class MPCAction:
    """Optimal first-stage DA schedule and immediate physical dispatch from MPC."""

    p_da_schedule_mw: np.ndarray
    p_da_0_mw: float
    p_chg_mw: float
    p_dis_mw: float
    expected_revenue_eur: float
    cvar_eur: float
    solver_ms: float
    status: str = "optimal"


class StochasticCoOptMPC:
    """Two-stage Stochastic MPC maximizing `(1 - lambda) * E[R] + lambda * CVaR_alpha(R)`."""

    def __init__(
        self,
        battery_config: BatteryConfig,
        optimizer_config: OptimizerConfig,
    ) -> None:
        self.battery_config = battery_config
        self.optimizer_config = optimizer_config

    def solve_step(
        self,
        scenarios: PriceScenarios,
        init_soc_mwh: float | None = None,
        locked_p_da: np.ndarray | None = None,
        remaining_discharge_mwh: float | None = None,
    ) -> MPCAction:
        """Solve one rolling-horizon CVaR stochastic co-optimization step via HiGHS.

        Parameters
        ----------
        scenarios:
            `PriceScenarios` with shape `(S, T)` for DA, shortage, and surplus prices.
        init_soc_mwh:
            Current physical battery SoC (MWh) at the start of the horizon.
        locked_p_da:
            Optional fixed Day-Ahead nominations (MW) of length `T` once gate
            closure has passed. If `None`, optimizes `P_DA` as a first-stage decision.
        remaining_discharge_mwh:
            Remaining allowable discharge MWh for the current delivery day.
        """
        t0 = time.perf_counter()
        n_scen, horizon = scenarios.da_prices.shape
        if n_scen < 1 or horizon < 1:
            raise ValueError("Scenarios must have positive scenario count and horizon.")
        probs = np.asarray(scenarios.probabilities, dtype=np.float64)
        if not np.isclose(probs.sum(), 1.0, atol=1e-5):
            probs = probs / probs.sum()

        cfg = self.battery_config
        opt = self.optimizer_config
        dt = cfg.dt_hours
        p_max = cfg.power_mw
        max_imb_mw = opt.max_imbalance_fraction * p_max
        lam = opt.cvar_weight_lambda
        alpha = opt.cvar_alpha
        soc_0 = cfg.soc_init_mwh if init_soc_mwh is None else float(init_soc_mwh)
        soc_0 = min(max(soc_0, cfg.soc_min_mwh), cfg.soc_max_mwh)

        # Variable layout:
        #   p_da:     0 .. T-1
        #   z_0:      T (binary immediate charge/discharge exclusivity)
        #   scen s:   base_s + [p_chg(T), p_dis(T), soc(T), dpos(T), dneg(T)]
        #   zeta:     off_zeta
        #   u_s:      off_u .. off_u + S - 1
        off_da = 0
        idx_z0 = horizon
        scen_stride = 5 * horizon
        off_scen0 = horizon + 1
        off_zeta = off_scen0 + n_scen * scen_stride
        off_u = off_zeta + 1
        n_vars = off_u + n_scen

        def scen_offsets(s: int) -> tuple[int, int, int, int, int]:
            base = off_scen0 + s * scen_stride
            return (
                base,  # p_chg
                base + horizon,  # p_dis
                base + 2 * horizon,  # soc
                base + 3 * horizon,  # dpos
                base + 4 * horizon,  # dneg
            )

        c = np.zeros(n_vars, dtype=np.float64)
        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.zeros(n_vars, dtype=np.float64)

        # First-stage P_DA bounds
        if locked_p_da is not None:
            locked = np.asarray(locked_p_da, dtype=np.float64).ravel()
            if locked.size != horizon:
                raise ValueError(
                    f"locked_p_da length ({locked.size}) must match horizon ({horizon})."
                )
            locked = np.clip(locked, -p_max, p_max)
            lb[off_da : off_da + horizon] = locked
            ub[off_da : off_da + horizon] = locked
        else:
            lb[off_da : off_da + horizon] = -p_max
            ub[off_da : off_da + horizon] = p_max

        # Binary z_0 bounds
        lb[idx_z0] = 0.0
        ub[idx_z0] = 1.0

        # Scenario bounds and expected-revenue objective terms
        eps_tie = 1e-6
        w_exp = 1.0 - lam
        for s in range(n_scen):
            p_s = float(probs[s])
            o_chg, o_dis, o_soc, o_dpos, o_dneg = scen_offsets(s)
            lb[o_chg : o_chg + horizon] = 0.0
            ub[o_chg : o_chg + horizon] = p_max
            lb[o_dis : o_dis + horizon] = 0.0
            ub[o_dis : o_dis + horizon] = p_max
            lb[o_soc : o_soc + horizon] = cfg.soc_min_mwh
            ub[o_soc : o_soc + horizon] = cfg.soc_max_mwh
            lb[o_dpos : o_dpos + horizon] = 0.0
            ub[o_dpos : o_dpos + horizon] = max_imb_mw
            lb[o_dneg : o_dneg + horizon] = 0.0
            ub[o_dneg : o_dneg + horizon] = max_imb_mw

            da_s = scenarios.da_prices[s]
            surp_s = scenarios.surplus_prices[s]
            short_s = scenarios.shortage_prices[s]

            # Minimize -[(1 - lam) * E[R_s]]
            c[off_da : off_da + horizon] += -w_exp * p_s * da_s * dt
            c[o_chg : o_chg + horizon] += (
                w_exp * p_s * cfg.degradation_cost_eur_per_mwh * dt
            )
            c[o_dis : o_dis + horizon] += (
                w_exp * p_s * cfg.degradation_cost_eur_per_mwh * dt
            )
            c[o_dpos : o_dpos + horizon] += (-w_exp * p_s * surp_s + p_s * eps_tie) * dt
            c[o_dneg : o_dneg + horizon] += (w_exp * p_s * short_s + p_s * eps_tie) * dt

        # CVaR bounds and objective terms: minimize -lam * (zeta - (1/(1-alpha)) * sum(p_s * u_s))
        lb[off_zeta] = -np.inf
        ub[off_zeta] = np.inf
        c[off_zeta] = -lam

        inv_tail = 1.0 / (1.0 - alpha)
        for s in range(n_scen):
            lb[off_u + s] = 0.0
            ub[off_u + s] = np.inf
            c[off_u + s] = lam * float(probs[s]) * inv_tail

        integrality = np.zeros(n_vars, dtype=np.int8)
        integrality[idx_z0] = 1

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        con_lb: list[float] = []
        con_ub: list[float] = []
        row_idx = 0

        # 1. Immediate step t=0 binary exclusivity on scenario 0
        s0_chg, s0_dis, _, _, _ = scen_offsets(0)
        rows.extend([row_idx, row_idx])
        cols.extend([s0_chg, idx_z0])
        vals.extend([1.0, p_max])
        con_lb.append(-np.inf)
        con_ub.append(p_max)
        row_idx += 1

        rows.extend([row_idx, row_idx])
        cols.extend([s0_dis, idx_z0])
        vals.extend([1.0, -p_max])
        con_lb.append(-np.inf)
        con_ub.append(0.0)
        row_idx += 1

        # 2. Non-anticipativity at t=0 across scenarios s >= 1
        for s in range(1, n_scen):
            o_chg, o_dis, _, _, _ = scen_offsets(s)
            rows.extend([row_idx, row_idx])
            cols.extend([o_chg, s0_chg])
            vals.extend([1.0, -1.0])
            con_lb.append(0.0)
            con_ub.append(0.0)
            row_idx += 1

            rows.extend([row_idx, row_idx])
            cols.extend([o_dis, s0_dis])
            vals.extend([1.0, -1.0])
            con_lb.append(0.0)
            con_ub.append(0.0)
            row_idx += 1

        inv_eta_dis = 1.0 / cfg.eta_discharge
        full_day_mwh = cfg.max_daily_cycles * cfg.usable_capacity_mwh
        n_blocks = (horizon + 95) // 96

        # 3. Per-scenario physics, linking, cycle cap, and CVaR epigraph
        for s in range(n_scen):
            o_chg, o_dis, o_soc, o_dpos, o_dneg = scen_offsets(s)
            da_s = scenarios.da_prices[s]
            surp_s = scenarios.surplus_prices[s]
            short_s = scenarios.shortage_prices[s]

            for t in range(horizon):
                # Future step power envelope (t >= 1)
                if t >= 1:
                    rows.extend([row_idx, row_idx])
                    cols.extend([o_chg + t, o_dis + t])
                    vals.extend([1.0, 1.0])
                    con_lb.append(-np.inf)
                    con_ub.append(p_max)
                    row_idx += 1

                # SoC dynamics
                rows.extend([row_idx, row_idx, row_idx])
                cols.extend([o_soc + t, o_chg + t, o_dis + t])
                vals.extend([1.0, -cfg.eta_charge * dt, inv_eta_dis * dt])
                if t == 0:
                    con_lb.append(soc_0)
                    con_ub.append(soc_0)
                else:
                    rows.append(row_idx)
                    cols.append(o_soc + t - 1)
                    vals.append(-1.0)
                    con_lb.append(0.0)
                    con_ub.append(0.0)
                row_idx += 1

                # Imbalance linking: (p_dis - p_chg) - p_da - dpos + dneg == 0
                rows.extend([row_idx, row_idx, row_idx, row_idx, row_idx])
                cols.extend([o_dis + t, o_chg + t, off_da + t, o_dpos + t, o_dneg + t])
                vals.extend([1.0, -1.0, -1.0, -1.0, 1.0])
                con_lb.append(0.0)
                con_ub.append(0.0)
                row_idx += 1

            # Daily discharge cycle cap per 96-PTU block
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
                    cols.append(o_dis + t)
                    vals.append(dt)
                con_lb.append(-np.inf)
                con_ub.append(cap_mwh)
                row_idx += 1

            # CVaR epigraph: R_s + u_s - zeta >= 0
            for t in range(horizon):
                rows.extend([row_idx, row_idx, row_idx, row_idx, row_idx])
                cols.extend([off_da + t, o_dpos + t, o_dneg + t, o_chg + t, o_dis + t])
                vals.extend(
                    [
                        float(da_s[t]) * dt,
                        float(surp_s[t]) * dt,
                        -float(short_s[t]) * dt,
                        -cfg.degradation_cost_eur_per_mwh * dt,
                        -cfg.degradation_cost_eur_per_mwh * dt,
                    ]
                )
            rows.extend([row_idx, row_idx])
            cols.extend([off_u + s, off_zeta])
            vals.extend([1.0, -1.0])
            con_lb.append(0.0)
            con_ub.append(np.inf)
            row_idx += 1

        a_mat = csc_matrix(
            (vals, (rows, cols)), shape=(row_idx, n_vars), dtype=np.float64
        )
        result = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, con_lb, con_ub),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not result.success or result.x is None:
            raise RuntimeError(f"StochasticCoOptMPC failed to solve: {result.message}")

        x = result.x
        p_da_sched = np.clip(x[off_da : off_da + horizon], -p_max, p_max)
        p_chg_0 = float(np.clip(x[s0_chg], 0.0, p_max))
        p_dis_0 = float(np.clip(x[s0_dis], 0.0, p_max))

        # Compute exact realized scenario revenues, expected revenue, and CVaR
        scen_revs = np.empty(n_scen, dtype=np.float64)
        for s in range(n_scen):
            o_chg, o_dis, _, o_dpos, o_dneg = scen_offsets(s)
            rev_t = (
                scenarios.da_prices[s] * p_da_sched
                + scenarios.surplus_prices[s] * x[o_dpos : o_dpos + horizon]
                - scenarios.shortage_prices[s] * x[o_dneg : o_dneg + horizon]
                - cfg.degradation_cost_eur_per_mwh
                * (x[o_chg : o_chg + horizon] + x[o_dis : o_dis + horizon])
            ) * dt
            scen_revs[s] = float(np.sum(rev_t))

        expected_rev = float(np.dot(probs, scen_revs))
        zeta_val = float(x[off_zeta])
        u_vals = np.maximum(x[off_u : off_u + n_scen], 0.0)
        cvar_val = float(zeta_val - inv_tail * np.dot(probs, u_vals))

        return MPCAction(
            p_da_schedule_mw=p_da_sched,
            p_da_0_mw=float(p_da_sched[0]),
            p_chg_mw=p_chg_0,
            p_dis_mw=p_dis_0,
            expected_revenue_eur=expected_rev,
            cvar_eur=cvar_val,
            solver_ms=elapsed_ms,
            status="optimal",
        )
