"""Executive overview page and shared data loaders for nl-bess-coopt dashboard."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import streamlit as st

DEFAULT_LEADERBOARD_PATH = Path("models/artifacts/leaderboard.csv")
DEFAULT_DISPATCH_PATH = Path("data/processed/backtest_dispatch.parquet")
DEFAULT_DIAGNOSTICS_PATH = Path("data/processed/forecast_diagnostics.parquet")


def load_leaderboard(
    path: str | Path = DEFAULT_LEADERBOARD_PATH,
) -> pl.DataFrame | None:
    """Load the strategy leaderboard CSV, returning None if absent."""
    file_path = Path(path)
    if not file_path.exists():
        return None
    return pl.read_csv(file_path)


def load_dispatch_traces(
    path: str | Path = DEFAULT_DISPATCH_PATH,
) -> pl.DataFrame | None:
    """Load per-PTU backtest dispatch traces Parquet, returning None if absent."""
    file_path = Path(path)
    if not file_path.exists():
        return None
    return pl.read_parquet(file_path)


def load_forecast_diagnostics(
    path: str | Path = DEFAULT_DIAGNOSTICS_PATH,
) -> pl.DataFrame | None:
    """Load Test-split forecast diagnostics Parquet, returning None if absent."""
    file_path = Path(path)
    if not file_path.exists():
        return None
    return pl.read_parquet(file_path)


def select_best_realistic_strategy(
    leaderboard: pl.DataFrame,
) -> dict[str, object] | None:
    """Return the top-performing non-Oracle strategy row as a dict."""
    realistic = leaderboard.filter(
        pl.col("strategy") != "Perfect_Foresight_Oracle"
    ).sort("total_net_pnl_eur", descending=True)
    if realistic.is_empty():
        return None
    return realistic.row(0, named=True)


def render() -> None:
    """Render the executive overview page."""
    st.set_page_config(
        page_title="nl-bess-coopt | Dutch BESS Co-Optimization",
        layout="wide",
    )

    st.title("Dutch BESS Day-Ahead and Imbalance Co-Optimization")
    st.caption(
        "10 MW / 20 MWh Grid-Scale Battery | EPEX SPOT NL 15-min MTU + TenneT Passive Balancing"
    )

    leaderboard = load_leaderboard()
    if leaderboard is None or leaderboard.is_empty():
        st.warning(
            "No leaderboard found at models/artifacts/leaderboard.csv. "
            "Run `python run_pipeline.py --stage all --quick --synthetic` to generate results."
        )
    else:
        best = select_best_realistic_strategy(leaderboard)
        if best is not None:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                label=f"Best Realistic ({best['strategy']})",
                value=f"{float(best['annualized_eur_per_mw_yr']):,.0f} EUR/MW/yr",
            )
            col2.metric(
                label="Oracle Capture Rate",
                value=f"{float(best['capture_rate_pct']):.2f}%",
            )
            col3.metric(
                label="Conformal Coverage (Target 90%)",
                value=f"{float(best['conformal_coverage_pct']):.2f}%",
            )
            col4.metric(
                label="Average Daily Cycles",
                value=f"{float(best['avg_daily_cycles']):.3f} / 2.0",
            )

        st.subheader("Latest Benchmark Summary")
        st.dataframe(leaderboard.to_pandas(), use_container_width=True, hide_index=True)

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("System Architecture")
        st.markdown("""
            - **Data Layer**: ENTSO-E Day-Ahead & fundamentals + TenneT imbalance settlement
              aligned in UTC via DuckDB and Polars LazyFrames with strict gate-closure lags.
            - **Probabilistic Forecasting**: Multi-quantile LightGBM (`q10`, `q50`, `q90`)
              calibrated via Split Conformalized Quantile Regression (CQR) on the Validation
              split, paired with a 4-state TenneT regulation regime classifier.
            - **Optimization Engine**: Open-source HiGHS MILP/LP solvers comparing Heuristic,
              Deterministic DA MILP, Two-Stage Stochastic CVaR MPC, and Perfect Foresight Oracle.
            """)
    with right:
        st.subheader("Dutch Market Mechanics (NL Bidding Zone)")
        st.markdown("""
            - **Asset**: 10.0 MW / 20.0 MWh (10-90% usable SoC = 16.0 MWh), 94% one-way
              efficiency, 12.0 EUR/MWh degradation penalty, 2.0 cycles/day warranty cap.
            - **Day-Ahead Gate Closure**: 12:00 CET on D-1 for all 96 15-minute PTUs of day D.
            - **TenneT Settlement**: Single pricing in regulation states `-1`, `0`, `+1`
              (`price_shortage == price_surplus`); dual pricing in state `2`
              (`price_shortage > price_surplus`) penalizing both long and short deviations.
            """)


if __name__ == "__main__":
    render()
