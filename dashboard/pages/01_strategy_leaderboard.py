"""Page 1: Strategy Leaderboard and Cumulative / Daily PnL Comparisons."""

from __future__ import annotations

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from dashboard.app import load_dispatch_traces, load_leaderboard


def build_cumulative_pnl_figure(dispatch_df: pl.DataFrame) -> go.Figure:
    """Create interactive Plotly cumulative PnL curve across all strategies."""
    fig = go.Figure()
    strategies = dispatch_df["strategy"].unique(maintain_order=True).to_list()
    for strat in strategies:
        sub = dispatch_df.filter(pl.col("strategy") == strat).sort("timestamp_utc")
        fig.add_trace(
            go.Scatter(
                x=sub["timestamp_utc"].to_list(),
                y=sub["cum_pnl_eur"].to_list(),
                mode="lines",
                name=strat,
                line={"width": 2.2},
            )
        )
    fig.update_layout(
        title="Cumulative Realized Net PnL Over Test Window (EUR)",
        xaxis_title="UTC Timestamp",
        yaxis_title="Cumulative Net PnL (EUR)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        margin={"l": 50, "r": 20, "t": 70, "b": 40},
    )
    return fig


def build_daily_pnl_figure(dispatch_df: pl.DataFrame) -> go.Figure:
    """Create grouped bar chart comparing daily realized PnL across strategies."""
    daily = (
        dispatch_df.group_by(["delivery_date_local", "strategy"])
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
                name=strat,
            )
        )
    fig.update_layout(
        title="Daily Realized Net PnL Comparison (EUR/Day)",
        xaxis_title="Local Delivery Date (Europe/Amsterdam)",
        yaxis_title="Daily Net PnL (EUR)",
        barmode="group",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        margin={"l": 50, "r": 20, "t": 70, "b": 40},
    )
    return fig


def render() -> None:
    """Render the Strategy Leaderboard page."""
    st.set_page_config(
        page_title="Strategy Leaderboard | nl-bess-coopt",
        layout="wide",
    )
    st.title("Strategy Leaderboard")

    leaderboard = load_leaderboard()
    if leaderboard is None or leaderboard.is_empty():
        st.warning("Leaderboard CSV not found. Run the backtest pipeline first.")
        return

    st.subheader("Performance Summary Across All 4 Strategies")
    st.dataframe(leaderboard.to_pandas(), use_container_width=True, hide_index=True)

    dispatch_df = load_dispatch_traces()
    if dispatch_df is None or dispatch_df.is_empty():
        st.info(
            "Dispatch traces Parquet not found at data/processed/backtest_dispatch.parquet."
        )
        return

    st.plotly_chart(build_cumulative_pnl_figure(dispatch_df), use_container_width=True)
    st.plotly_chart(build_daily_pnl_figure(dispatch_df), use_container_width=True)


if __name__ == "__main__":
    render()
