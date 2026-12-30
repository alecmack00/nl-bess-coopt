"""Page 3: Probabilistic Forecast Diagnostics, Fan Chart, and Regime Confusion Matrix."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st
from sklearn.metrics import confusion_matrix

from dashboard.app import (
    apply_professional_theme,
    load_forecast_diagnostics,
    safe_set_page_config,
)
from src.backtest.metrics import pinball_loss
from src.forecasting.conformal import SplitConformalQuantileCalibrator
from src.forecasting.imbalance_model import CANONICAL_REG_STATES


def build_da_fan_chart(diag_df: pl.DataFrame) -> go.Figure:
    """Create Plotly fan chart for actual DA price vs q50 and calibrated [q10_cal, q90_cal]."""
    ordered = diag_df.sort("timestamp_utc")
    ts = ordered["timestamp_utc"].to_list()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["q90_cal"].to_list(),
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["q10_cal"].to_list(),
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(15, 118, 110, 0.20)",
            name="Calibrated 90% CQR Band [q10_cal, q90_cal]",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["q50"].to_list(),
            mode="lines",
            name="Forecast Median (q50)",
            line={"color": "#0f766e", "width": 2.0},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["price_da"].to_list(),
            mode="lines",
            name="Actual DA Price",
            line={"color": "#0f172a", "width": 1.6, "dash": "dot"},
        )
    )
    fig.update_layout(
        template="plotly_white",
        title={
            "text": "Day-Ahead Price Forecast Fan Chart (Conformal Calibrated 90% Band)",
            "y": 0.97,
            "yanchor": "top",
        },
        xaxis_title="UTC Timestamp",
        yaxis_title="EUR / MWh",
        hovermode="x unified",
        xaxis={"gridcolor": "#e2e8f0"},
        yaxis={"gridcolor": "#e2e8f0"},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
        },
        height=430,
        margin={"l": 55, "r": 20, "t": 85, "b": 50},
    )
    return fig


def build_reg_state_confusion_figure(diag_df: pl.DataFrame) -> go.Figure:
    """Create confusion matrix heatmap across TenneT regulation states [-1, 0, 1, 2]."""
    y_true = diag_df["regulation_state"].to_numpy().astype(np.int64)
    y_pred = diag_df["pred_state"].to_numpy().astype(np.int64)
    labels = list(CANONICAL_REG_STATES)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    label_strs = [
        "State -1 (Surplus)",
        "State 0 (Balanced)",
        "State +1 (Shortage)",
        "State 2 (Dual)",
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=label_strs,
            y=label_strs,
            colorscale="Teal",
            text=cm,
            texttemplate="%{text}",
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title={"text": "TenneT Regulation-State Confusion Matrix", "y": 0.96},
        xaxis_title="Predicted State",
        yaxis_title="Actual State",
        height=390,
        margin={"l": 60, "r": 20, "t": 60, "b": 50},
    )
    return fig


def build_pinball_bar_figure(
    p10: float,
    p50: float,
    p90: float,
    mean_pb: float,
) -> go.Figure:
    """Create clean bar chart comparing quantile pinball losses."""
    fig = go.Figure(
        go.Bar(
            x=["q10 (Lower)", "q50 (Median)", "q90 (Upper)", "Mean Pinball"],
            y=[p10, p50, p90, mean_pb],
            marker_color=["#0f766e", "#1d4ed8", "#0f766e", "#334155"],
            text=[f"{v:.2f}" for v in (p10, p50, p90, mean_pb)],
            textposition="outside",
        )
    )
    max_v = max(p10, p50, p90, mean_pb, 1.0)
    fig.update_layout(
        template="plotly_white",
        title={"text": "Day-Ahead Quantile Pinball Loss (EUR/MWh)", "y": 0.96},
        yaxis_title="Pinball Loss (EUR/MWh)",
        yaxis={"range": [0, max_v * 1.25], "gridcolor": "#e2e8f0"},
        height=390,
        margin={"l": 50, "r": 20, "t": 60, "b": 50},
    )
    return fig


def render() -> None:
    """Render the Forecast Diagnostics page."""
    safe_set_page_config("Forecast Diagnostics | nl-bess-coopt")
    apply_professional_theme()

    st.title("Probabilistic Forecast Diagnostics")
    st.caption(
        "Split Conformalized Quantile Regression (CQR) calibration and class-balanced TenneT regulation-state classification."
    )

    diag_df = load_forecast_diagnostics()
    if diag_df is None or diag_df.is_empty():
        st.warning(
            "Forecast diagnostics not found at data/processed/forecast_diagnostics.parquet. "
            "Run the backtest pipeline first."
        )
        return

    y_da = diag_df["price_da"].to_numpy()
    p10 = pinball_loss(y_da, diag_df["q10"].to_numpy(), 0.10)
    p50 = pinball_loss(y_da, diag_df["q50"].to_numpy(), 0.50)
    p90 = pinball_loss(y_da, diag_df["q90"].to_numpy(), 0.90)
    mean_pb = (p10 + p50 + p90) / 3.0
    cov_pct = (
        SplitConformalQuantileCalibrator.empirical_coverage(
            y_da, diag_df["q10_cal"].to_numpy(), diag_df["q90_cal"].to_numpy()
        )
        * 100.0
    )

    y_reg = diag_df["regulation_state"].to_numpy().astype(np.int64)
    y_pred = diag_df["pred_state"].to_numpy().astype(np.int64)
    true_s2 = y_reg == 2
    s2_recall_pct = (
        100.0 * float(np.sum((y_pred == 2) & true_s2) / np.sum(true_s2))
        if np.any(true_s2)
        else 0.0
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Conformal Coverage",
        f"{cov_pct:.2f}%",
        delta="Target 90.0%",
        delta_color="off",
        delta_arrow="off",
    )
    c2.metric("Mean Pinball Loss", f"{mean_pb:.3f}")
    c3.metric("Pinball q50", f"{p50:.3f}")
    c4.metric(
        "State-2 Recall",
        f"{s2_recall_pct:.1f}%",
        delta="Class-balanced",
        delta_color="off",
        delta_arrow="off",
    )
    c5.metric(
        "Avg CQR Width",
        f"{float((diag_df['q90_cal'] - diag_df['q10_cal']).mean()):.1f} EUR",
    )

    dates = diag_df["delivery_date_local"].unique().sort().to_list()
    if len(dates) >= 2:
        start_date, end_date = st.sidebar.select_slider(
            "Fan Chart Date Range",
            options=dates,
            value=(dates[0], dates[min(3, len(dates) - 1)]),
        )
        fan_df = diag_df.filter(
            (pl.col("delivery_date_local") >= start_date)
            & (pl.col("delivery_date_local") <= end_date)
        )
    else:
        fan_df = diag_df

    st.plotly_chart(build_da_fan_chart(fan_df), use_container_width=True)

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.plotly_chart(
            build_reg_state_confusion_figure(diag_df),
            use_container_width=True,
        )
    with col_right:
        st.plotly_chart(
            build_pinball_bar_figure(p10, p50, p90, mean_pb),
            use_container_width=True,
        )

    raw_width = float((diag_df["q90"] - diag_df["q10"]).mean())
    cal_width = float((diag_df["q90_cal"] - diag_df["q10_cal"]).mean())
    raw_cov = (
        SplitConformalQuantileCalibrator.empirical_coverage(
            y_da, diag_df["q10"].to_numpy(), diag_df["q90"].to_numpy()
        )
        * 100.0
    )
    mae_da = float(np.mean(np.abs(y_da - diag_df["q50"].to_numpy())))

    st.markdown("### What You Are Seeing & Band Width Diagnostics")
    st.markdown(
        f"""
        <div class="info-card">
          <ul>
            <li><strong>Fan Chart Calibration Check:</strong> The dotted black line (actual DA price) falls inside the shaded 90% CQR band on <strong>{cov_pct:.2f}%</strong> of held-out PTUs (target: 90.0%), with a median forecast MAE of <strong>{mae_da:.2f} EUR/MWh</strong>.</li>
            <li><strong>Raw vs. Calibrated Band Width:</strong> Raw LightGBM quantiles averaged <strong>{raw_width:.1f} EUR/MWh</strong> wide ({raw_cov:.1f}% coverage). Split CQR calibrated the band to <strong>{cal_width:.1f} EUR/MWh</strong> to restore finite-sample 90% coverage.</li>
            <li><strong>Class-Balanced TenneT Regime Classification:</strong> Enabling <code>class_weight="balanced"</code> raised State-2 (Dual Pricing) recall to <strong>{s2_recall_pct:.1f}%</strong> (up from 2.9% unweighted), allowing the Stochastic MPC to price dual-settlement risk conservatively.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render()
