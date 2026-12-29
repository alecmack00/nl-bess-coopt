"""Page 3: Probabilistic Forecast Diagnostics, Fan Chart, and Regime Confusion Matrix."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st
from sklearn.metrics import confusion_matrix

from dashboard.app import load_forecast_diagnostics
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
            fillcolor="rgba(31, 119, 180, 0.22)",
            name="Calibrated CQR Band [q10_cal, q90_cal]",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["q50"].to_list(),
            mode="lines",
            name="Forecast Median (q50)",
            line={"color": "#1f77b4", "width": 1.8},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=ordered["price_da"].to_list(),
            mode="lines",
            name="Actual DA Price",
            line={"color": "#111111", "width": 1.4, "dash": "dot"},
        )
    )
    fig.update_layout(
        title="Day-Ahead Price Forecast Fan Chart (Conformal Calibrated 90% Band)",
        xaxis_title="UTC Timestamp",
        yaxis_title="EUR / MWh",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        margin={"l": 50, "r": 20, "t": 70, "b": 40},
    )
    return fig


def build_reg_state_confusion_figure(diag_df: pl.DataFrame) -> go.Figure:
    """Create confusion matrix heatmap across TenneT regulation states [-1, 0, 1, 2]."""
    y_true = diag_df["regulation_state"].to_numpy().astype(np.int64)
    y_pred = diag_df["pred_state"].to_numpy().astype(np.int64)
    labels = list(CANONICAL_REG_STATES)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    label_strs = [f"State {s:+d}" if s != 0 else "State 0" for s in labels]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=label_strs,
            y=label_strs,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="TenneT Regulation-State Confusion Matrix (Test Split)",
        xaxis_title="Predicted State",
        yaxis_title="Actual State",
        margin={"l": 60, "r": 20, "t": 60, "b": 50},
    )
    return fig


def render() -> None:
    """Render the Forecast Diagnostics page."""
    st.set_page_config(
        page_title="Forecast Diagnostics | nl-bess-coopt",
        layout="wide",
    )
    st.title("Probabilistic Forecast Diagnostics")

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

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Conformal Coverage", f"{cov_pct:.2f}%")
    c2.metric("Mean Pinball Loss", f"{mean_pb:.4f}")
    c3.metric("Pinball q10", f"{p10:.4f}")
    c4.metric("Pinball q50", f"{p50:.4f}")
    c5.metric("Pinball q90", f"{p90:.4f}")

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
    st.plotly_chart(
        build_reg_state_confusion_figure(diag_df),
        use_container_width=True,
    )


if __name__ == "__main__":
    render()
