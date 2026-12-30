"""Walk-forward backtest simulator comparing all 5 BESS dispatch benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.metrics import (
    compute_forecast_kpis,
    compute_mtm_equity,
    compute_trading_kpis,
)
from src.backtest.settlement import compute_ptu_settlement
from src.forecasting.imbalance_model import ImbalanceRegimeForecaster
from src.optimization.battery_model import BatteryPhysics
from src.optimization.heuristic_baseline import HeuristicStrategy
from src.optimization.milp_baseline import DeterministicDAMILP, PerfectForesightOracle
from src.optimization.stochastic_mpc import StochasticCoOptMPC
from src.utils.config_parser import AppConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

STRATEGY_NAMES: tuple[str, ...] = (
    "Heuristic_Baseline",
    "Deterministic_DA_MILP",
    "Stochastic_CoOpt_MPC",
    "DA_Perfect_Foresight_Oracle",
    "Full_CoOpt_Oracle",
)


@dataclass(frozen=True)
class BacktestResults:
    """Outputs of a complete walk-forward evaluation across all benchmark strategies."""

    leaderboard: pl.DataFrame
    dispatch_traces: pl.DataFrame
    forecast_diagnostics: pl.DataFrame
    forecast_kpis: dict[str, float]


def _build_dispatch_frame(
    test_df: pl.DataFrame,
    strategy: str,
    p_da: np.ndarray,
    p_chg: np.ndarray,
    p_dis: np.ndarray,
    soc_mwh: np.ndarray,
    da_rev: np.ndarray,
    imb_rev: np.ndarray,
    deg_eur: np.ndarray,
    net_pnl: np.ndarray,
    capacity_mwh: float,
    soc_init_mwh: float,
) -> pl.DataFrame:
    p_phys = p_dis - p_chg
    delta_p = p_phys - p_da
    cum_pnl = np.cumsum(net_pnl)
    price_da = test_df["price_da"].to_numpy().astype(np.float64)
    mtm_equity = compute_mtm_equity(
        cum_cash_pnl_eur=cum_pnl,
        soc_mwh=soc_mwh,
        price_da=price_da,
        soc_init_mwh=soc_init_mwh,
    )
    return pl.DataFrame(
        {
            "timestamp_utc": test_df["timestamp_utc"],
            "delivery_date_local": test_df["delivery_date_local"],
            "strategy": [strategy] * test_df.height,
            "price_da": test_df["price_da"],
            "price_shortage": test_df["price_shortage"],
            "price_surplus": test_df["price_surplus"],
            "regulation_state": test_df["regulation_state"],
            "p_da_mw": p_da,
            "p_chg_mw": p_chg,
            "p_dis_mw": p_dis,
            "p_phys_mw": p_phys,
            "delta_p_mw": delta_p,
            "soc_mwh": soc_mwh,
            "soc_pct": (soc_mwh / capacity_mwh) * 100.0,
            "da_revenue_eur": da_rev,
            "imbalance_revenue_eur": imb_rev,
            "degradation_cost_eur": deg_eur,
            "net_pnl_eur": net_pnl,
            "cum_pnl_eur": cum_pnl,
            "mtm_equity_eur": mtm_equity,
        }
    )


def _execute_strategy_trace(
    test_df: pl.DataFrame,
    strategy: str,
    config: AppConfig,
    da_preds: dict[str, np.ndarray],
    imb_preds: dict[str, np.ndarray],
) -> tuple[pl.DataFrame, float]:
    """Simulate a single strategy day-by-day over the Test split."""
    n_ptus = test_df.height
    b_cfg = config.battery
    o_cfg = config.optimizer
    physics = BatteryPhysics(b_cfg)
    state = physics.initial_state()

    realized_da = test_df["price_da"].to_numpy().astype(np.float64)
    realized_surp = test_df["price_surplus"].to_numpy().astype(np.float64)
    realized_short = test_df["price_shortage"].to_numpy().astype(np.float64)

    p_da_arr = np.zeros(n_ptus, dtype=np.float64)
    p_chg_arr = np.zeros(n_ptus, dtype=np.float64)
    p_dis_arr = np.zeros(n_ptus, dtype=np.float64)
    soc_arr = np.zeros(n_ptus, dtype=np.float64)
    da_rev_arr = np.zeros(n_ptus, dtype=np.float64)
    imb_rev_arr = np.zeros(n_ptus, dtype=np.float64)
    deg_arr = np.zeros(n_ptus, dtype=np.float64)
    net_pnl_arr = np.zeros(n_ptus, dtype=np.float64)

    heuristic = HeuristicStrategy(b_cfg, o_cfg)
    det_milp = DeterministicDAMILP(b_cfg, o_cfg)
    oracle = PerfectForesightOracle(b_cfg, o_cfg)
    mpc = StochasticCoOptMPC(b_cfg, o_cfg)

    solver_times_ms: list[float] = []
    n_days = (n_ptus + 95) // 96

    for day_idx in range(n_days):
        start_idx = day_idx * 96
        end_idx = min((day_idx + 1) * 96, n_ptus)
        day_len = end_idx - start_idx
        state = physics.reset_daily_counters(state)

        if strategy == "Heuristic_Baseline":
            plan = heuristic.plan_day(
                da_preds["q50"][start_idx:end_idx], init_soc_mwh=state.soc_mwh
            )
            solver_times_ms.append(plan.solver_ms)
            day_p_da, day_p_chg, day_p_dis = plan.p_da_mw, plan.p_chg_mw, plan.p_dis_mw
        elif strategy == "Deterministic_DA_MILP":
            plan = det_milp.solve(
                da_preds["q50"][start_idx:end_idx], init_soc_mwh=state.soc_mwh
            )
            solver_times_ms.append(plan.solver_ms)
            day_p_da, day_p_chg, day_p_dis = plan.p_da_mw, plan.p_chg_mw, plan.p_dis_mw
        elif strategy == "DA_Perfect_Foresight_Oracle":
            plan = det_milp.solve(
                realized_da[start_idx:end_idx], init_soc_mwh=state.soc_mwh
            )
            solver_times_ms.append(plan.solver_ms)
            day_p_da, day_p_chg, day_p_dis = plan.p_da_mw, plan.p_chg_mw, plan.p_dis_mw
        elif strategy == "Full_CoOpt_Oracle":
            plan = oracle.solve(
                price_da=realized_da[start_idx:end_idx],
                price_surplus=realized_surp[start_idx:end_idx],
                price_shortage=realized_short[start_idx:end_idx],
                init_soc_mwh=state.soc_mwh,
            )
            solver_times_ms.append(plan.solver_ms)
            day_p_da, day_p_chg, day_p_dis = plan.p_da_mw, plan.p_chg_mw, plan.p_dis_mw
        elif strategy == "Stochastic_CoOpt_MPC":
            # 1. At Day-Ahead gate closure (D-1 12:00 CET): lock physically-backed
            #    Day-Ahead nominations via exact DA MILP on q50 forecasts.
            day_imb_preds = {k: v[start_idx:end_idx] for k, v in imb_preds.items()}
            gate_plan = det_milp.solve(
                da_preds["q50"][start_idx:end_idx], init_soc_mwh=state.soc_mwh
            )
            solver_times_ms.append(gate_plan.solver_ms)
            locked_p_da = gate_plan.p_da_mw

            # 2. Rolling intraday execution with locked P_DA, known cleared DA prices,
            #    full remaining-day horizon, and Markov-decayed imbalance scenarios.
            day_p_da = locked_p_da.copy()
            known_day_da = realized_da[start_idx:end_idx]
            known_da_preds = {
                "q10_cal": known_day_da,
                "q10": known_day_da,
                "q50": known_day_da,
                "q90": known_day_da,
                "q90_cal": known_day_da,
            }

            for local_t in range(day_len):
                sub_scenarios = ImbalanceRegimeForecaster.generate_scenarios(
                    da_preds={k: v[local_t:day_len] for k, v in known_da_preds.items()},
                    imb_preds={k: v[local_t:day_len] for k, v in day_imb_preds.items()},
                    n_scenarios=o_cfg.n_scenarios,
                    horizon_decay=0.30,
                )
                step_action = mpc.solve_step(
                    scenarios=sub_scenarios,
                    init_soc_mwh=state.soc_mwh,
                    locked_p_da=locked_p_da[local_t:day_len],
                    remaining_discharge_mwh=physics.remaining_daily_discharge_mwh(
                        state
                    ),
                )
                solver_times_ms.append(step_action.solver_ms)

                state, act_chg, act_dis, _ = physics.step(
                    state, step_action.p_chg_mw, step_action.p_dis_mw
                )
                global_t = start_idx + local_t
                settlement = compute_ptu_settlement(
                    p_da=float(day_p_da[local_t]),
                    p_chg=act_chg,
                    p_dis=act_dis,
                    price_da=float(realized_da[global_t]),
                    price_surplus=float(realized_surp[global_t]),
                    price_shortage=float(realized_short[global_t]),
                    deg_cost=b_cfg.degradation_cost_eur_per_mwh,
                    dt=b_cfg.dt_hours,
                )
                p_da_arr[global_t] = day_p_da[local_t]
                p_chg_arr[global_t] = act_chg
                p_dis_arr[global_t] = act_dis
                soc_arr[global_t] = state.soc_mwh
                da_rev_arr[global_t] = settlement.da_revenue_eur
                imb_rev_arr[global_t] = settlement.imbalance_revenue_eur
                deg_arr[global_t] = settlement.degradation_cost_eur
                net_pnl_arr[global_t] = settlement.net_pnl_eur
            continue
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Step through physical battery and settle each PTU for non-rolling strategies
        for local_t in range(day_len):
            global_t = start_idx + local_t
            state, act_chg, act_dis, _ = physics.step(
                state, float(day_p_chg[local_t]), float(day_p_dis[local_t])
            )
            settlement = compute_ptu_settlement(
                p_da=float(day_p_da[local_t]),
                p_chg=act_chg,
                p_dis=act_dis,
                price_da=float(realized_da[global_t]),
                price_surplus=float(realized_surp[global_t]),
                price_shortage=float(realized_short[global_t]),
                deg_cost=b_cfg.degradation_cost_eur_per_mwh,
                dt=b_cfg.dt_hours,
            )
            p_da_arr[global_t] = day_p_da[local_t]
            p_chg_arr[global_t] = act_chg
            p_dis_arr[global_t] = act_dis
            soc_arr[global_t] = state.soc_mwh
            da_rev_arr[global_t] = settlement.da_revenue_eur
            imb_rev_arr[global_t] = settlement.imbalance_revenue_eur
            deg_arr[global_t] = settlement.degradation_cost_eur
            net_pnl_arr[global_t] = settlement.net_pnl_eur

    trace_df = _build_dispatch_frame(
        test_df=test_df,
        strategy=strategy,
        p_da=p_da_arr,
        p_chg=p_chg_arr,
        p_dis=p_dis_arr,
        soc_mwh=soc_arr,
        da_rev=da_rev_arr,
        imb_rev=imb_rev_arr,
        deg_eur=deg_arr,
        net_pnl=net_pnl_arr,
        capacity_mwh=b_cfg.capacity_mwh,
        soc_init_mwh=b_cfg.soc_init_mwh,
    )
    avg_ms = float(np.mean(solver_times_ms)) if solver_times_ms else 0.0
    return trace_df, avg_ms


def run_walk_forward_backtest(
    test_df: pl.DataFrame,
    da_preds: dict[str, np.ndarray],
    imb_preds: dict[str, np.ndarray],
    config: AppConfig,
    dispatch_output_path: str | Path = "data/processed/backtest_dispatch.parquet",
    diagnostics_output_path: str | Path = "data/processed/forecast_diagnostics.parquet",
    leaderboard_output_path: str | Path = "models/artifacts/leaderboard.csv",
) -> BacktestResults:
    """Run all 5 benchmark strategies over the held-out Test split and save artifacts."""
    ordered_test = test_df.sort("timestamp_utc")

    # 1. Forecast diagnostics table & KPIs
    forecast_kpis = compute_forecast_kpis(
        y_da_true=ordered_test["price_da"].to_numpy(),
        da_preds=da_preds,
        y_reg_true=ordered_test["regulation_state"].to_numpy(),
        imb_preds=imb_preds,
    )
    probs = imb_preds["state_probs"]
    diagnostics_df = pl.DataFrame(
        {
            "timestamp_utc": ordered_test["timestamp_utc"],
            "delivery_date_local": ordered_test["delivery_date_local"],
            "price_da": ordered_test["price_da"],
            "q10": da_preds["q10"],
            "q50": da_preds["q50"],
            "q90": da_preds["q90"],
            "q10_cal": da_preds["q10_cal"],
            "q90_cal": da_preds["q90_cal"],
            "regulation_state": ordered_test["regulation_state"],
            "pred_state": imb_preds["pred_state"],
            "prob_state_neg1": probs[:, 0],
            "prob_state_0": probs[:, 1],
            "prob_state_1": probs[:, 2],
            "prob_state_2": probs[:, 3],
            "imb_spread": ordered_test["imb_spread"],
            "spread_q10": imb_preds["spread_q10"],
            "spread_q50": imb_preds["spread_q50"],
            "spread_q90": imb_preds["spread_q90"],
        }
    )

    # 2. Execute all 5 strategies
    traces: dict[str, pl.DataFrame] = {}
    solver_ms_map: dict[str, float] = {}
    for strategy in STRATEGY_NAMES:
        logger.info("Running walk-forward backtest for strategy: %s", strategy)
        trace_df, avg_ms = _execute_strategy_trace(
            test_df=ordered_test,
            strategy=strategy,
            config=config,
            da_preds=da_preds,
            imb_preds=imb_preds,
        )
        traces[strategy] = trace_df
        solver_ms_map[strategy] = avg_ms

    da_oracle_pnl = float(traces["DA_Perfect_Foresight_Oracle"]["net_pnl_eur"].sum())
    full_oracle_pnl = float(traces["Full_CoOpt_Oracle"]["net_pnl_eur"].sum())

    # 3. Assemble leaderboard rows
    rows: list[dict[str, object]] = []
    for strategy in STRATEGY_NAMES:
        kpis = compute_trading_kpis(
            dispatch_df=traces[strategy],
            battery_config=config.battery,
            da_oracle_pnl_eur=da_oracle_pnl,
            full_oracle_pnl_eur=full_oracle_pnl,
            avg_solver_ms=solver_ms_map[strategy],
        )
        rows.append(
            {
                "strategy": strategy,
                **kpis,
                "conformal_coverage_pct": forecast_kpis["conformal_coverage_pct"],
                "mean_pinball_loss": forecast_kpis["mean_pinball_loss"],
                "reg_state_2_recall": forecast_kpis["reg_state_2_recall"],
            }
        )

    leaderboard_df = pl.DataFrame(rows).sort("total_net_pnl_eur", descending=True)
    all_traces_df = pl.concat(list(traces.values()), how="vertical")

    # 4. Persist artifacts
    disp_path = Path(dispatch_output_path)
    disp_path.parent.mkdir(parents=True, exist_ok=True)
    all_traces_df.write_parquet(disp_path)

    diag_path = Path(diagnostics_output_path)
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_df.write_parquet(diag_path)

    lb_path = Path(leaderboard_output_path)
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard_df.write_csv(lb_path)

    logger.info(
        "Saved backtest outputs: dispatch=%s, diagnostics=%s, leaderboard=%s",
        disp_path,
        diag_path,
        lb_path,
    )
    return BacktestResults(
        leaderboard=leaderboard_df,
        dispatch_traces=all_traces_df,
        forecast_diagnostics=diagnostics_df,
        forecast_kpis=forecast_kpis,
    )
