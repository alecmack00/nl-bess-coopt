"""Page 2: 15-Minute Dispatch and SoC Trajectory Inspector."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import plotly.graph_objects as go
import polars as pl
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.app import (
    apply_professional_theme,
    load_dispatch_traces,
    safe_set_page_config,
    strategy_display_name,
)


def build_dispatch_figure(trace_df: pl.DataFrame, strategy: str) -> go.Figure:
    """Create dual-panel Plotly figure: prices (top) and MW dispatch + SoC% (bottom)."""
    ordered = trace_df.sort("timestamp_utc")
    ts = ordered["timestamp_utc"].to_list()
    label = strategy_display_name(strategy)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        subplot_titles=(
            "15-Minute Day-Ahead vs. TenneT Imbalance Prices (EUR/MWh)",
            f"{label}: Charge/Discharge (MW), DA Nomination & State of Charge (%)",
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
            line={"color": "#1d4ed8", "width": 2.2},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["price_shortage"].to_list(),
            mode="lines",
            name="Imbalance Shortage",
            line={"color": "#dc2626", "width": 1.2, "dash": "dot"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["price_surplus"].to_list(),
            mode="lines",
            name="Imbalance Surplus",
            line={"color": "#0f766e", "width": 1.2, "dash": "dash"},
        ),
        row=1,
        col=1,
    )

    # Bottom panel: Charge/Discharge MW bars, DA nomination line, and SoC (%) on right axis
    fig.add_trace(
        go.Bar(
            x=ts,
            y=ordered["p_dis_mw"].to_list(),
            name="Discharge (+MW)",
            marker_color="#0f766e",
            opacity=0.72,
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
            marker_color="#dc2626",
            opacity=0.72,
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
            line={"color": "#0f172a", "width": 1.8, "shape": "hv"},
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
            line={"color": "#d97706", "width": 2.4},
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    # Reference lines for 10% and 90% usable SoC limits
    fig.add_hline(
        y=90.0,
        line_dash="dot",
        line_color="#94a3b8",
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.add_hline(
        y=10.0,
        line_dash="dot",
        line_color="#94a3b8",
        row=2,
        col=1,
        secondary_y=True,
    )

    fig.update_yaxes(title_text="EUR / MWh", gridcolor="#e2e8f0", row=1, col=1)
    fig.update_yaxes(
        title_text="Power (MW)",
        range=[-11.5, 11.5],
        gridcolor="#e2e8f0",
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="SoC (%)",
        range=[0, 100],
        tick0=0,
        dtick=20,
        showgrid=False,
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.update_xaxes(title_text="UTC Timestamp", gridcolor="#e2e8f0", row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        height=760,
        barmode="relative",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 55, "t": 95, "b": 50},
    )
    return fig


def render() -> None:
    """Render the Dispatch Inspector page."""
    safe_set_page_config("Dispatch Inspector | nl-bess-coopt")
    apply_professional_theme()

    st.title("15-Minute Dispatch Inspector")
    st.caption(
        "Inspect battery charge/discharge power, Day-Ahead nominations, imbalance deviations, and SoC warranty limits."
    )

    dispatch_df = load_dispatch_traces()
    if dispatch_df is None or dispatch_df.is_empty():
        st.warning(
            "Dispatch traces not found at data/processed/backtest_dispatch.parquet. "
            "Run the backtest pipeline first."
        )
        return

    strategies = dispatch_df["strategy"].unique(maintain_order=True).to_list()
    default_idx = (
        strategies.index("Stochastic_CoOpt_MPC")
        if "Stochastic_CoOpt_MPC" in strategies
        else 0
    )
    selected_strategy = st.sidebar.selectbox(
        "Strategy",
        strategies,
        index=default_idx,
        format_func=strategy_display_name,
    )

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

    n_imb_ptus = int(filtered.filter(pl.col("delta_p_mw").abs() > 1e-3).height)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Window Net PnL", f"{float(filtered['net_pnl_eur'].sum()):,.2f} EUR")
    c2.metric(
        "Day-Ahead Revenue", f"{float(filtered['da_revenue_eur'].sum()):,.2f} EUR"
    )
    c3.metric(
        "Imbalance Revenue",
        f"{float(filtered['imbalance_revenue_eur'].sum()):,.2f} EUR",
        delta=f"{n_imb_ptus} active PTUs",
        delta_color="off",
        delta_arrow="off",
    )
    c4.metric(
        "Degradation Cost",
        f"{float(filtered['degradation_cost_eur'].sum()):,.2f} EUR",
    )

    st.plotly_chart(
        build_dispatch_figure(filtered, selected_strategy),
        use_container_width=True,
    )

    min_soc = float(filtered["soc_pct"].min())
    max_soc = float(filtered["soc_pct"].max())
    sim_violations = int(
        filtered.filter(
            (pl.col("p_chg_mw") > 1e-6) & (pl.col("p_dis_mw") > 1e-6)
        ).height
    )
    st.markdown("### How to Read This Dispatch & Physical Health Check")
    st.markdown(
        f"""
        <div class="info-card">
          <ul>
            <li><strong>Top Panel (Prices):</strong> Compares the cleared 15-minute EPEX SPOT NL Day-Ahead price (blue) against TenneT Shortage (red dotted) and Surplus (teal dashed) settlement prices. Where red and teal separate, TenneT is in <strong>State 2 dual pricing</strong>.</li>
            <li><strong>Bottom Panel (Battery Actions &amp; SoC):</strong> Red bars below zero show charging (buying cheap power); teal bars above zero show discharging (selling into peaks). The black step line is the locked Day-Ahead nomination; any gap between bars and the black line is active passive balancing.</li>
            <li><strong>Physical Verification (Selected Window):</strong> SoC stayed strictly inside <strong>{min_soc:.1f}% - {max_soc:.1f}%</strong> (allowed warranty band: 10% - 90%, dashed lines), simultaneous charge/discharge violations = <strong>{sim_violations}</strong>, and passive balancing was active on <strong>{n_imb_ptus} PTUs</strong>.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render()
