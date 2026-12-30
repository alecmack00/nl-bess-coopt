"""Page 1: Strategy Leaderboard, Cumulative PnL, Daily PnL, and PnL Attribution."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from dashboard.app import (
    STRATEGY_COLORS,
    apply_professional_theme,
    format_leaderboard_for_display,
    load_dispatch_traces,
    load_leaderboard,
    strategy_display_name,
)


def build_cumulative_pnl_figure(
    dispatch_df: pl.DataFrame,
    include_oracle: bool = True,
) -> go.Figure:
    """Create interactive Plotly cumulative PnL curve across strategies."""
    data = (
        dispatch_df
        if include_oracle
        else dispatch_df.filter(pl.col("strategy") != "Perfect_Foresight_Oracle")
    )
    fig = go.Figure()
    strategies = data["strategy"].unique(maintain_order=True).to_list()
    for strat in strategies:
        sub = data.filter(pl.col("strategy") == strat).sort("timestamp_utc")
        is_oracle = strat == "Perfect_Foresight_Oracle"
        fig.add_trace(
            go.Scatter(
                x=sub["timestamp_utc"].to_list(),
                y=sub["cum_pnl_eur"].to_list(),
                mode="lines",
                name=strategy_display_name(strat),
                line={
                    "width": 2.4 if not is_oracle else 1.8,
                    "color": STRATEGY_COLORS.get(strat, "#334155"),
                    "dash": "dash" if is_oracle else "solid",
                },
            )
        )
    fig.update_layout(
        template="plotly_white",
        title="Cumulative Realized Net PnL Over Test Window (EUR)",
        xaxis_title="UTC Timestamp",
        yaxis_title="Cumulative Net PnL (EUR)",
        hovermode="x unified",
        xaxis={"gridcolor": "#e2e8f0"},
        yaxis={"gridcolor": "#e2e8f0"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        height=400,
        margin={"l": 50, "r": 20, "t": 70, "b": 40},
    )
    return fig


def build_daily_pnl_figure(
    dispatch_df: pl.DataFrame,
    include_oracle: bool = True,
) -> go.Figure:
    """Create grouped bar chart comparing daily realized PnL across strategies."""
    data = (
        dispatch_df
        if include_oracle
        else dispatch_df.filter(pl.col("strategy") != "Perfect_Foresight_Oracle")
    )
    daily = (
        data.group_by(["delivery_date_local", "strategy"])
        .agg(pl.col("net_pnl_eur").sum().alias("daily_pnl_eur"))
        .sort(["delivery_date_local", "strategy"])
    )
    fig = go.Figure()
    strategies = daily["strategy"].unique(maintain_order=True).to_list()
    for strat in strategies:
        sub = daily.filter(pl.col("strategy") == strat).sort("delivery_date_local")
        fig.add_trace(
            go.Bar(
                x=[str(d) for d in sub["delivery_date_local"].to_list()],
                y=sub["daily_pnl_eur"].to_list(),
                name=strategy_display_name(strat),
                marker_color=STRATEGY_COLORS.get(strat, "#334155"),
            )
        )
    fig.update_layout(
        template="plotly_white",
        title="Daily Realized Net PnL Comparison (EUR / Day)",
        xaxis_title="Local Delivery Date (Europe/Amsterdam)",
        yaxis_title="Daily Net PnL (EUR)",
        barmode="group",
        xaxis={"gridcolor": "#e2e8f0"},
        yaxis={"gridcolor": "#e2e8f0"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        height=380,
        margin={"l": 50, "r": 20, "t": 70, "b": 40},
    )
    return fig


def build_pnl_attribution_figure(
    dispatch_df: pl.DataFrame,
    include_oracle: bool = False,
) -> go.Figure:
    """Create stacked bar chart decomposing Net PnL into DA, Imbalance, and Degradation."""
    data = (
        dispatch_df
        if include_oracle
        else dispatch_df.filter(pl.col("strategy") != "Perfect_Foresight_Oracle")
    )
    agg = (
        data.group_by("strategy")
        .agg(
            pl.col("da_revenue_eur").sum().alias("da_rev"),
            pl.col("imbalance_revenue_eur").sum().alias("imb_rev"),
            (-pl.col("degradation_cost_eur").sum()).alias("deg_cost"),
            pl.col("net_pnl_eur").sum().alias("net_pnl"),
        )
        .sort("net_pnl", descending=True)
    )
    labels = [strategy_display_name(s) for s in agg["strategy"].to_list()]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=agg["da_rev"].to_list(),
            name="Day-Ahead Revenue",
            marker_color="#1d4ed8",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=agg["imb_rev"].to_list(),
            name="Imbalance Revenue",
            marker_color="#0f766e",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=agg["deg_cost"].to_list(),
            name="Degradation Cost",
            marker_color="#dc2626",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title="PnL Attribution Breakdown (EUR)",
        yaxis_title="EUR",
        barmode="relative",
        yaxis={"gridcolor": "#e2e8f0", "zerolinecolor": "#94a3b8"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        height=380,
        margin={"l": 50, "r": 20, "t": 70, "b": 40},
    )
    return fig


def render() -> None:
    """Render the Strategy Leaderboard page."""
    st.set_page_config(
        page_title="Strategy Leaderboard | nl-bess-coopt",
        layout="wide",
    )
    apply_professional_theme()

    st.title("Strategy Leaderboard")
    st.caption(
        "Out-of-sample walk-forward comparison across Day-Ahead arbitrage and TenneT passive balancing."
    )

    leaderboard = load_leaderboard()
    if leaderboard is None or leaderboard.is_empty():
        st.warning("Leaderboard CSV not found. Run the backtest pipeline first.")
        return

    st.dataframe(
        format_leaderboard_for_display(leaderboard),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Net PnL (EUR)": st.column_config.NumberColumn(format="%.2f"),
            "Annualized (EUR/MW/yr)": st.column_config.NumberColumn(format="%,.0f"),
            "Oracle Capture (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Daily Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "Daily Sortino": st.column_config.NumberColumn(format="%.2f"),
            "Max Drawdown (EUR)": st.column_config.NumberColumn(format="%,.2f"),
            "Cycles / Day": st.column_config.NumberColumn(format="%.3f"),
            "Avg Solver (ms)": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    dispatch_df = load_dispatch_traces()
    if dispatch_df is None or dispatch_df.is_empty():
        st.info(
            "Dispatch traces Parquet not found at data/processed/backtest_dispatch.parquet."
        )
        return

    include_oracle = st.sidebar.checkbox(
        "Include Perfect Foresight Oracle in Charts",
        value=False,
        help="Oracle has a much larger PnL scale; uncheck to inspect realistic strategies clearly.",
    )

    st.plotly_chart(
        build_cumulative_pnl_figure(dispatch_df, include_oracle=include_oracle),
        use_container_width=True,
    )

    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        st.plotly_chart(
            build_daily_pnl_figure(dispatch_df, include_oracle=include_oracle),
            use_container_width=True,
        )
    with col_right:
        st.plotly_chart(
            build_pnl_attribution_figure(dispatch_df, include_oracle=include_oracle),
            use_container_width=True,
        )


if __name__ == "__main__":
    render()
