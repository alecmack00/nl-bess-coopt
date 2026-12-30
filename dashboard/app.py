"""Executive overview page, shared styling, data loaders, and st.navigation entrypoint."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_DASHBOARD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DASHBOARD_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import plotly.graph_objects as go
import polars as pl
import streamlit as st

DEFAULT_LEADERBOARD_PATH = _REPO_ROOT / "models/artifacts/leaderboard.csv"
DEFAULT_DISPATCH_PATH = _REPO_ROOT / "data/processed/backtest_dispatch.parquet"
DEFAULT_DIAGNOSTICS_PATH = _REPO_ROOT / "data/processed/forecast_diagnostics.parquet"

ORACLE_STRATEGIES: frozenset[str] = frozenset(
    {"Full_CoOpt_Oracle", "DA_Perfect_Foresight_Oracle", "Perfect_Foresight_Oracle"}
)

STRATEGY_LABELS: dict[str, str] = {
    "Full_CoOpt_Oracle": "Full Co-Opt Oracle",
    "DA_Perfect_Foresight_Oracle": "DA Perfect Foresight Oracle",
    "Perfect_Foresight_Oracle": "Full Co-Opt Oracle",
    "Deterministic_DA_MILP": "Deterministic DA MILP",
    "Stochastic_CoOpt_MPC": "Stochastic Co-Opt MPC",
    "Heuristic_Baseline": "Heuristic Baseline",
}

STRATEGY_COLORS: dict[str, str] = {
    "Full_CoOpt_Oracle": "#64748b",
    "DA_Perfect_Foresight_Oracle": "#475569",
    "Perfect_Foresight_Oracle": "#64748b",
    "Deterministic_DA_MILP": "#1d4ed8",
    "Stochastic_CoOpt_MPC": "#0f766e",
    "Heuristic_Baseline": "#d97706",
}


def safe_set_page_config(title: str) -> None:
    """Set Streamlit page config safely whether run via st.navigation or standalone."""
    try:
        st.set_page_config(page_title=title, layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def apply_professional_theme() -> None:
    """Inject restrained, clean institutional CSS for metric cards and spacing."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 18px;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
            letter-spacing: 0.01em;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.60rem;
            font-weight: 700;
            color: #0f172a;
        }
        .spec-banner {
            background: #f1f5f9;
            border-left: 4px solid #0f766e;
            border-radius: 6px;
            padding: 10px 16px;
            margin-bottom: 1.25rem;
            color: #334155;
            font-size: 0.90rem;
        }
        .info-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 18px 20px;
            height: 100%;
        }
        .info-card h4 {
            margin-top: 0;
            margin-bottom: 0.65rem;
            color: #0f172a;
            font-size: 1.02rem;
        }
        .info-card ul {
            margin: 0;
            padding-left: 1.15rem;
            color: #334155;
            font-size: 0.90rem;
            line-height: 1.55;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def strategy_display_name(strategy: str) -> str:
    """Return clean display name for a strategy identifier."""
    return STRATEGY_LABELS.get(strategy, strategy.replace("_", " "))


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
        ~pl.col("strategy").is_in(list(ORACLE_STRATEGIES))
    ).sort("total_net_pnl_eur", descending=True)
    if realistic.is_empty():
        return None
    return realistic.row(0, named=True)


def _format_sortino(val: object) -> str:
    if val is None:
        return "N/A"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(fval) or math.isinf(fval):
        return "N/A"
    return f"{fval:.2f}"


def format_leaderboard_for_display(leaderboard: pl.DataFrame) -> pd.DataFrame:
    """Format leaderboard columns cleanly with executive-friendly labels."""
    pdf = leaderboard.to_pandas().copy()
    pdf["strategy"] = pdf["strategy"].map(strategy_display_name)
    if "daily_sortino" in pdf.columns:
        pdf["daily_sortino"] = pdf["daily_sortino"].map(_format_sortino)

    rename_map = {
        "strategy": "Strategy",
        "total_net_pnl_eur": "Net PnL (EUR)",
        "annualized_eur_per_mw_yr": "Annualized (EUR/MW/yr)",
        "da_oracle_capture_pct": "DA Capture (%)",
        "full_oracle_capture_pct": "Full Oracle Capture (%)",
        "daily_sharpe": "MtM Sharpe",
        "daily_sortino": "MtM Sortino",
        "max_drawdown_eur": "MtM Max DD (EUR)",
        "avg_daily_cycles": "Cycles / Day",
        "avg_solver_ms": "Avg Solver (ms)",
    }
    keep_cols = [c for c in rename_map if c in pdf.columns]
    return pdf[keep_cols].rename(columns=rename_map)


def leaderboard_column_config() -> dict[str, object]:
    """Shared Streamlit column_config formatting for leaderboard DataFrames."""
    return {
        "Net PnL (EUR)": st.column_config.NumberColumn(format="%,.2f"),
        "Annualized (EUR/MW/yr)": st.column_config.NumberColumn(format="%,.0f"),
        "DA Capture (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "Full Oracle Capture (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "MtM Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "MtM Sortino": st.column_config.TextColumn(),
        "MtM Max DD (EUR)": st.column_config.NumberColumn(format="%,.2f"),
        "Cycles / Day": st.column_config.NumberColumn(format="%.3f"),
        "Avg Solver (ms)": st.column_config.NumberColumn(format="%.2f"),
    }


def build_overview_revenue_figure(leaderboard: pl.DataFrame) -> go.Figure:
    """Horizontal bar chart comparing annualized EUR/MW/yr of realistic strategies."""
    realistic = leaderboard.filter(
        ~pl.col("strategy").is_in(list(ORACLE_STRATEGIES))
    ).sort("annualized_eur_per_mw_yr", descending=False)
    labels = [strategy_display_name(s) for s in realistic["strategy"].to_list()]
    values = realistic["annualized_eur_per_mw_yr"].to_list()
    colors = [
        STRATEGY_COLORS.get(s, "#334155") for s in realistic["strategy"].to_list()
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:,.0f} EUR/MW/yr" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    max_val = max(values) if values else 1.0
    fig.update_layout(
        template="plotly_white",
        title={
            "text": "Annualized Revenue: Realistic Strategies (EUR/MW/yr)",
            "y": 0.95,
        },
        xaxis_title="EUR / MW / Year",
        xaxis={"range": [0, max_val * 1.30], "gridcolor": "#e2e8f0"},
        yaxis={"title": ""},
        height=320,
        margin={"l": 20, "r": 35, "t": 55, "b": 45},
    )
    return fig


def build_overview_risk_return_figure(leaderboard: pl.DataFrame) -> go.Figure:
    """Scatter plot showing MtM Daily Sharpe vs MtM Max Drawdown for realistic strategies."""
    realistic = leaderboard.filter(~pl.col("strategy").is_in(list(ORACLE_STRATEGIES)))
    xs = [float(v) for v in realistic["max_drawdown_eur"].to_list()]
    ys = [float(v) for v in realistic["daily_sharpe"].to_list()]

    x_min, x_max = (min(xs), max(xs)) if xs else (0.0, 1.0)
    y_min, y_max = (min(ys), max(ys)) if ys else (0.0, 1.0)
    x_span = max(x_max - x_min, 100.0)
    y_span = max(y_max - y_min, 2.0)

    fig = go.Figure()
    for row in realistic.iter_rows(named=True):
        strat = str(row["strategy"])
        x_val = float(row["max_drawdown_eur"])
        y_val = float(row["daily_sharpe"])
        text_pos = "middle right" if x_val <= (x_min + x_max) / 2.0 else "middle left"

        fig.add_trace(
            go.Scatter(
                x=[x_val],
                y=[y_val],
                mode="markers+text",
                name=strategy_display_name(strat),
                text=[f"  {strategy_display_name(strat)}  "],
                textposition=text_pos,
                cliponaxis=False,
                marker={
                    "size": 15,
                    "color": STRATEGY_COLORS.get(strat, "#334155"),
                    "line": {"width": 1.5, "color": "#ffffff"},
                },
                hovertemplate=(
                    f"<b>{strategy_display_name(strat)}</b><br>"
                    "MtM Daily Sharpe: %{y:.2f}<br>"
                    "MtM Max Drawdown: %{x:,.0f} EUR<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        template="plotly_white",
        title={"text": "Risk-Adjusted Profile (Upper-Left Is Better)", "y": 0.95},
        xaxis_title="MtM Max Drawdown (EUR)",
        yaxis_title="Annualized MtM Daily Sharpe",
        showlegend=False,
        height=320,
        xaxis={
            "range": [x_min - 0.35 * x_span, x_max + 0.35 * x_span],
            "gridcolor": "#e2e8f0",
        },
        yaxis={
            "range": [y_min - 0.35 * y_span, y_max + 0.35 * y_span],
            "gridcolor": "#e2e8f0",
        },
        margin={"l": 55, "r": 35, "t": 55, "b": 45},
    )
    return fig


def render_overview() -> None:
    """Render the executive overview page."""
    apply_professional_theme()

    st.title("Dutch BESS Day-Ahead & Imbalance Co-Optimization")
    st.markdown(
        '<div class="spec-banner">'
        "<strong>Asset:</strong> 10.0 MW / 20.0 MWh (2h) &nbsp;|&nbsp; "
        "<strong>Usable SoC:</strong> 10% - 90% (16 MWh) &nbsp;|&nbsp; "
        "<strong>Efficiency:</strong> 94% one-way (88.4% RT) &nbsp;|&nbsp; "
        "<strong>Degradation:</strong> 12 EUR/MWh &nbsp;|&nbsp; "
        "<strong>Market:</strong> EPEX SPOT NL (15-min MTU) + TenneT Verrekenprijzen"
        "</div>",
        unsafe_allow_html=True,
    )

    leaderboard = load_leaderboard()
    if leaderboard is None or leaderboard.is_empty():
        st.warning(
            "No leaderboard found at models/artifacts/leaderboard.csv. "
            "Run `python run_pipeline.py --stage all --synthetic` to generate results."
        )
        return

    best = select_best_realistic_strategy(leaderboard)
    heur_rows = leaderboard.filter(pl.col("strategy") == "Heuristic_Baseline")
    mpc_rows = leaderboard.filter(pl.col("strategy") == "Stochastic_CoOpt_MPC")

    if best is not None:
        heur_rev = (
            float(heur_rows["annualized_eur_per_mw_yr"][0])
            if not heur_rows.is_empty()
            else None
        )
        best_rev = float(best["annualized_eur_per_mw_yr"])
        rev_delta = (
            f"+{best_rev - heur_rev:,.0f} vs Heuristic"
            if heur_rev is not None
            else None
        )
        da_cap = float(best.get("da_oracle_capture_pct", 0.0))
        mpc_dd = (
            float(mpc_rows["max_drawdown_eur"][0])
            if not mpc_rows.is_empty()
            else float(best["max_drawdown_eur"])
        )
        mpc_sharpe = (
            float(mpc_rows["daily_sharpe"][0])
            if not mpc_rows.is_empty()
            else float(best["daily_sharpe"])
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            label=f"Top Realistic ({strategy_display_name(str(best['strategy']))})",
            value=f"{best_rev:,.0f} EUR/MW/yr",
            delta=rev_delta,
        )
        c2.metric(
            label="Day-Ahead Oracle Capture",
            value=f"{da_cap:.1f}%",
            delta=f"MPC MtM Sharpe {mpc_sharpe:.2f}",
            delta_color="off",
            delta_arrow="off",
        )
        c3.metric(
            label="Conformal Coverage (90% Target)",
            value=f"{float(best['conformal_coverage_pct']):.2f}%",
            delta=f"Pinball {float(best['mean_pinball_loss']):.2f} EUR/MWh",
            delta_color="off",
            delta_arrow="off",
        )
        c4.metric(
            label="Average Daily Cycles",
            value=f"{float(best['avg_daily_cycles']):.2f} / 2.0",
            delta=f"MPC MtM Max DD {mpc_dd:,.0f} EUR",
            delta_color="off",
            delta_arrow="off",
        )

    st.markdown("### Visual Overview")
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(
            build_overview_revenue_figure(leaderboard), use_container_width=True
        )
    with chart_right:
        st.plotly_chart(
            build_overview_risk_return_figure(leaderboard), use_container_width=True
        )

    st.markdown("### Benchmark Summary")
    st.dataframe(
        format_leaderboard_for_display(leaderboard),
        use_container_width=True,
        hide_index=True,
        column_config=leaderboard_column_config(),
    )

    st.markdown("### System Architecture & Dutch Market Rules")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            <div class="info-card">
              <h4>Pipeline Architecture</h4>
              <ul>
                <li><strong>Leakage-Free Data:</strong> DuckDB + Polars alignment on UTC 15-min PTUs with D-2/D-7 Day-Ahead lags and &ge;2 PTU TenneT settlement lags.</li>
                <li><strong>Probabilistic Models:</strong> LightGBM multi-quantile DA forecaster calibrated via Split CQR on Validation, plus class-balanced 4-state TenneT regime classifier.</li>
                <li><strong>HiGHS Optimizers:</strong> Compares Heuristic, Deterministic DA MILP, Two-Stage Stochastic CVaR MPC, DA Perfect Foresight Oracle, and Full Co-Opt Oracle.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="info-card">
              <h4>Mark-to-Market Accounting &amp; Dual Oracles</h4>
              <ul>
                <li><strong>MtM Equity:</strong> Values stored SoC inventory at cleared DA prices so battery charging is never misreported as economic drawdown.</li>
                <li><strong>Dual-Oracle Benchmarks:</strong> Separates realistic DA arbitrage capture (<em>DA Perfect Foresight Oracle</em>) from theoretical imbalance spike foresight (<em>Full Co-Opt Oracle</em>).</li>
                <li><strong>TenneT Settlement:</strong> Single pricing in States -1, 0, +1; dual pricing in State 2 (shortage &gt; surplus) penalizing both long and short deviations.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def run_app() -> None:
    """Configure multi-page st.navigation with clean capitalized sidebar titles."""
    safe_set_page_config("nl-bess-coopt | Dutch BESS Co-Optimization")
    pages = [
        st.Page(render_overview, title="Overview", default=True),
        st.Page(
            str(_DASHBOARD_DIR / "pages" / "01_strategy_leaderboard.py"),
            title="Strategy Leaderboard",
        ),
        st.Page(
            str(_DASHBOARD_DIR / "pages" / "02_dispatch_inspector.py"),
            title="Dispatch Inspector",
        ),
        st.Page(
            str(_DASHBOARD_DIR / "pages" / "03_forecast_diagnostics.py"),
            title="Forecast Diagnostics",
        ),
    ]
    pg = st.navigation(pages)
    pg.run()


if __name__ == "__main__":
    run_app()
