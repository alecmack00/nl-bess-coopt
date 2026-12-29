"""Page 2: 15-Minute Dispatch and SoC Trajectory Inspector."""

from __future__ import annotations

import plotly.graph_objects as go
import polars as pl
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.app import load_dispatch_traces


def build_dispatch_figure(trace_df: pl.DataFrame, strategy: str) -> go.Figure:
    """Create dual-panel Plotly figure: prices (top) and MW dispatch + SoC% (bottom)."""
    ordered = trace_df.sort("timestamp_utc")
    ts = ordered["timestamp_utc"].to_list()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "15-Minute Day-Ahead vs. TenneT Imbalance Prices (EUR/MWh)",
            f"{strategy}: Physical Charge/Discharge (MW), DA Nomination & SoC (%)",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    # Top panel: prices
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["price_da"].to_list(),
            mode="lines",
            name="Day-Ahead Price",
            line={"color": "#1f77b4", "width": 2.0},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["price_shortage"].to_list(),
            mode="lines",
            name="Imbalance Shortage Price",
            line={"color": "#d62728", "width": 1.2, "dash": "dot"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["price_surplus"].to_list(),
            mode="lines",
            name="Imbalance Surplus Price",
            line={"color": "#2ca02c", "width": 1.2, "dash": "dash"},
        ),
        row=1,
        col=1,
    )

    # Bottom panel: Charge/Discharge MW bars, DA nomination line, and SoC (%) on right axis
    fig.add_trace(
        go.Bar(
            x=ts,
            y=ordered["p_dis_mw"].to_list(),
            name="Discharge (MW)",
            marker_color="#2ca02c",
            opacity=0.65,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=ts,
            y=(-ordered["p_chg_mw"]).to_list(),
            name="Charge (-MW)",
            marker_color="#d62728",
            opacity=0.65,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["p_da_mw"].to_list(),
            mode="lines",
            name="DA Nomination (MW)",
            line={"color": "#111111", "width": 1.6, "shape": "hv"},
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["soc_pct"].to_list(),
            mode="lines",
            name="State of Charge (%)",
            line={"color": "#ff7f0e", "width": 2.2},
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    fig.update_yaxes(title_text="EUR / MWh", row=1, col=1)
    fig.update_yaxes(title_text="Power (MW)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="SoC (%)", range=[0, 100], row=2, col=1, secondary_y=True
    )
    fig.update_xaxes(title_text="UTC Timestamp", row=2, col=1)
    fig.update_layout(
        height=720,
        barmode="relative",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "x": 0.0},
        margin={"l": 50, "r": 50, "t": 90, "b": 40},
    )
    return fig


def render() -> None:
    """Render the Dispatch Inspector page."""
    st.set_page_config(
        page_title="Dispatch Inspector | nl-bess-coopt",
        layout="wide",
    )
    st.title("15-Minute Dispatch Inspector")

    dispatch_df = load_dispatch_traces()
    if dispatch_df is None or dispatch_df.is_empty():
        st.warning(
            "Dispatch traces not found at data/processed/backtest_dispatch.parquet. "
            "Run the backtest pipeline first."
        )
        return

    strategies = dispatch_df["strategy"].unique(maintain_order=True).to_list()
    selected_strategy = st.sidebar.selectbox("Strategy", strategies, index=0)

    dates = dispatch_df["delivery_date_local"].unique().sort().to_list()
    if len(dates) >= 2:
        start_date, end_date = st.sidebar.select_slider(
            "Delivery Date Range",
            options=dates,
            value=(dates[0], dates[min(2, len(dates) - 1)]),
        )
    else:
        start_date = end_date = dates[0]

    filtered = dispatch_df.filter(
        (pl.col("strategy") == selected_strategy)
        & (pl.col("delivery_date_local") >= start_date)
        & (pl.col("delivery_date_local") <= end_date)
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Window Net PnL", f"{float(filtered['net_pnl_eur'].sum()):,.2f} EUR")
    c2.metric("DA Revenue", f"{float(filtered['da_revenue_eur'].sum()):,.2f} EUR")
    c3.metric(
        "Imbalance Revenue",
        f"{float(filtered['imbalance_revenue_eur'].sum()):,.2f} EUR",
    )
    c4.metric(
        "Degradation Cost", f"{float(filtered['degradation_cost_eur'].sum()):,.2f} EUR"
    )

    st.plotly_chart(
        build_dispatch_figure(filtered, selected_strategy),
        use_container_width=True,
    )


if __name__ == "__main__":
    render()
