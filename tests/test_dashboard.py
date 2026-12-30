"""Smoke tests for Streamlit dashboard imports, loaders, Plotly builders, and AppTest."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
from streamlit.testing.v1 import AppTest

from dashboard.app import (
    build_overview_revenue_figure,
    build_overview_risk_return_figure,
    format_leaderboard_for_display,
    load_dispatch_traces,
    load_forecast_diagnostics,
    load_leaderboard,
    select_best_realistic_strategy,
)


def _import_page_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dashboard_loaders_handle_missing_files_gracefully(tmp_path: Path) -> None:
    """Loaders return None when artifact files do not exist."""
    assert load_leaderboard(tmp_path / "missing.csv") is None
    assert load_dispatch_traces(tmp_path / "missing_dispatch.parquet") is None
    assert load_forecast_diagnostics(tmp_path / "missing_diag.parquet") is None


def test_dashboard_loaders_and_page_builders_with_populated_data(
    project_root: Path,
    tmp_path: Path,
) -> None:
    """All dashboard modules import cleanly and build valid Plotly figures."""
    lb_df = pl.DataFrame(
        {
            "strategy": [
                "Full_CoOpt_Oracle",
                "DA_Perfect_Foresight_Oracle",
                "Stochastic_CoOpt_MPC",
                "Deterministic_DA_MILP",
                "Heuristic_Baseline",
            ],
            "total_net_pnl_eur": [200000.0, 40000.0, 30200.0, 30100.0, 28000.0],
            "annualized_eur_per_mw_yr": [243333.0, 48667.0, 36743.0, 36621.0, 34066.0],
            "da_oracle_capture_pct": [500.0, 100.0, 75.5, 75.25, 70.0],
            "full_oracle_capture_pct": [100.0, 20.0, 15.1, 15.05, 14.0],
            "daily_sharpe": [80.0, 42.0, 31.0, 30.5, 27.0],
            "daily_sortino": [
                float("nan"),
                float("nan"),
                float("nan"),
                45.0,
                float("nan"),
            ],
            "max_drawdown_eur": [300.0, 400.0, 820.0, 830.0, 850.0],
            "avg_daily_cycles": [1.5, 1.6, 1.15, 1.15, 0.94],
            "avg_solver_ms": [12.0, 10.0, 16.0, 9.5, 0.2],
            "conformal_coverage_pct": [88.5, 88.5, 88.5, 88.5, 88.5],
            "mean_pinball_loss": [4.3, 4.3, 4.3, 4.3, 4.3],
            "reg_state_2_recall": [0.18, 0.18, 0.18, 0.18, 0.18],
        }
    )
    lb_path = tmp_path / "leaderboard.csv"
    lb_df.write_csv(lb_path)
    loaded_lb = load_leaderboard(lb_path)
    assert loaded_lb is not None and loaded_lb.height == 5

    best = select_best_realistic_strategy(loaded_lb)
    assert best is not None
    assert best["strategy"] == "Stochastic_CoOpt_MPC"

    formatted = format_leaderboard_for_display(loaded_lb)
    assert "DA Capture (%)" in formatted.columns
    assert "Full Oracle Capture (%)" in formatted.columns
    assert formatted["MtM Sortino"].iloc[0] == "N/A"
    assert formatted["MtM Sortino"].iloc[3] == "45.00"

    start = datetime(2025, 11, 1, 0, 0, tzinfo=UTC)
    ts = [start + timedelta(minutes=15 * i) for i in range(8)]
    dates = [t.date() for t in ts]

    disp_df = pl.DataFrame(
        {
            "timestamp_utc": pl.Series(ts, dtype=pl.Datetime("us", "UTC")),
            "delivery_date_local": dates,
            "strategy": ["Stochastic_CoOpt_MPC"] * 8,
            "price_da": [80.0, 85.0, 90.0, 110.0, 120.0, 105.0, 95.0, 88.0],
            "price_shortage": [90.0, 95.0, 100.0, 140.0, 150.0, 115.0, 100.0, 90.0],
            "price_surplus": [70.0, 85.0, 90.0, 80.0, 150.0, 95.0, 90.0, 88.0],
            "regulation_state": [2, 0, 0, 2, 1, 2, -1, 0],
            "p_da_mw": [-5.0, -5.0, 0.0, 5.0, 5.0, 0.0, 0.0, 0.0],
            "p_chg_mw": [5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "p_dis_mw": [0.0, 0.0, 0.0, 5.0, 7.0, 0.0, 0.0, 0.0],
            "p_phys_mw": [-5.0, -5.0, 0.0, 5.0, 7.0, 0.0, 0.0, 0.0],
            "delta_p_mw": [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
            "soc_mwh": [11.0, 12.0, 12.0, 10.6, 8.7, 8.7, 8.7, 8.7],
            "soc_pct": [55.0, 60.0, 60.0, 53.0, 43.5, 43.5, 43.5, 43.5],
            "da_revenue_eur": [-100.0, -106.25, 0.0, 137.5, 150.0, 0.0, 0.0, 0.0],
            "imbalance_revenue_eur": [0.0, 0.0, 0.0, 0.0, 75.0, 0.0, 0.0, 0.0],
            "degradation_cost_eur": [15.0, 15.0, 0.0, 15.0, 21.0, 0.0, 0.0, 0.0],
            "net_pnl_eur": [-115.0, -121.25, 0.0, 122.5, 204.0, 0.0, 0.0, 0.0],
            "cum_pnl_eur": [
                -115.0,
                -236.25,
                -236.25,
                -113.75,
                90.25,
                90.25,
                90.25,
                90.25,
            ],
            "mtm_equity_eur": [
                -35.0,
                -66.25,
                -56.25,
                -47.75,
                -65.75,
                -46.25,
                -33.25,
                -24.15,
            ],
        }
    )
    disp_path = tmp_path / "backtest_dispatch.parquet"
    disp_df.write_parquet(disp_path)
    loaded_disp = load_dispatch_traces(disp_path)
    assert loaded_disp is not None and loaded_disp.height == 8

    diag_df = pl.DataFrame(
        {
            "timestamp_utc": pl.Series(ts, dtype=pl.Datetime("us", "UTC")),
            "delivery_date_local": dates,
            "price_da": [80.0, 85.0, 90.0, 110.0, 120.0, 105.0, 95.0, 88.0],
            "q10": [70.0, 75.0, 80.0, 95.0, 105.0, 95.0, 85.0, 78.0],
            "q50": [81.0, 84.0, 91.0, 108.0, 118.0, 104.0, 94.0, 87.0],
            "q90": [92.0, 95.0, 102.0, 122.0, 132.0, 116.0, 106.0, 98.0],
            "q10_cal": [65.0, 70.0, 75.0, 90.0, 100.0, 90.0, 80.0, 73.0],
            "q90_cal": [97.0, 100.0, 107.0, 127.0, 137.0, 121.0, 111.0, 103.0],
            "regulation_state": [-1, 0, 1, 2, 1, 0, -1, 2],
            "pred_state": [-1, 0, 1, 1, 1, 0, -1, 2],
        }
    )
    diag_path = tmp_path / "forecast_diagnostics.parquet"
    diag_df.write_parquet(diag_path)
    loaded_diag = load_forecast_diagnostics(diag_path)
    assert loaded_diag is not None and loaded_diag.height == 8

    pages_dir = project_root / "dashboard" / "pages"
    p1 = _import_page_module("page_01", pages_dir / "01_strategy_leaderboard.py")
    p2 = _import_page_module("page_02", pages_dir / "02_dispatch_inspector.py")
    p3 = _import_page_module("page_03", pages_dir / "03_forecast_diagnostics.py")

    assert isinstance(build_overview_revenue_figure(loaded_lb), go.Figure)
    assert isinstance(build_overview_risk_return_figure(loaded_lb), go.Figure)
    assert isinstance(
        p1.build_cumulative_pnl_figure(loaded_disp, metric_mode="mtm"), go.Figure
    )
    assert isinstance(
        p1.build_cumulative_pnl_figure(loaded_disp, metric_mode="cashflow"), go.Figure
    )
    assert isinstance(p1.build_daily_pnl_figure(loaded_disp), go.Figure)
    assert isinstance(p1.build_pnl_attribution_figure(loaded_disp), go.Figure)
    fig_disp = p2.build_dispatch_figure(loaded_disp, "Stochastic_CoOpt_MPC")
    assert isinstance(fig_disp, go.Figure)
    assert fig_disp.layout.yaxis3.dtick == 20
    assert isinstance(p3.build_da_fan_chart(loaded_diag), go.Figure)
    assert isinstance(p3.build_reg_state_confusion_figure(loaded_diag), go.Figure)
    assert isinstance(p3.build_pinball_bar_figure(3.0, 4.0, 3.5, 3.5), go.Figure)


def test_all_streamlit_pages_render_without_exceptions(project_root: Path) -> None:
    """Execute app.py (st.navigation) and all 3 sub-pages via AppTest cleanly."""
    page_files = [
        project_root / "dashboard" / "app.py",
        project_root / "dashboard" / "pages" / "01_strategy_leaderboard.py",
        project_root / "dashboard" / "pages" / "02_dispatch_inspector.py",
        project_root / "dashboard" / "pages" / "03_forecast_diagnostics.py",
    ]
    for page_path in page_files:
        at = AppTest.from_file(str(page_path), default_timeout=15)
        at.run()
        assert not at.exception, f"Exception in {page_path.name}: {at.exception}"
