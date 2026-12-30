"""MLflow experiment tracking with parameter sanitization and headless Agg plotting."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import polars as pl

from src.backtest.simulator import BacktestResults
from src.utils.config_parser import AppConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_PARAM_LEN = 450


def _flatten_dict(
    data: dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    items: dict[str, Any] = {}
    for key, val in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else str(key)
        if isinstance(val, dict):
            items.update(_flatten_dict(val, parent_key=new_key, sep=sep))
        else:
            items[new_key] = val
    return items


def sanitize_params(params: dict[str, Any]) -> dict[str, str]:
    """Flatten nested parameters and truncate values strictly to <= 450 characters."""
    flat = _flatten_dict(params)
    sanitized: dict[str, str] = {}
    for key, val in flat.items():
        text = str(val)
        if len(text) > MAX_PARAM_LEN:
            text = text[: MAX_PARAM_LEN - 3] + "..."
        sanitized[key] = text
    return sanitized


def _plot_cumulative_pnl(dispatch_traces: pl.DataFrame, output_path: Path) -> None:
    """Render headless cumulative PnL comparison chart and safely close figure."""
    fig, ax = plt.subplots(figsize=(10, 5))
    try:
        strategies = dispatch_traces["strategy"].unique(maintain_order=True).to_list()
        for strat in strategies:
            sub = dispatch_traces.filter(pl.col("strategy") == strat).sort(
                "timestamp_utc"
            )
            y_col = (
                "mtm_equity_eur" if "mtm_equity_eur" in sub.columns else "cum_pnl_eur"
            )
            ax.plot(
                sub["timestamp_utc"].to_list(),
                sub[y_col].to_numpy(),
                label=strat,
                linewidth=1.8,
            )
        ax.set_title("Dutch BESS Co-Optimization: Mark-to-Market Equity (EUR)")
        ax.set_xlabel("UTC Timestamp")
        ax.set_ylabel("Mark-to-Market Equity (EUR)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)


def log_backtest_to_mlflow(
    results: BacktestResults,
    config: AppConfig,
    run_name: str = "nl-bess-coopt-backtest",
    experiment_name: str = "nl-bess-coopt",
    tracking_uri: str | None = None,
    extra_params: dict[str, Any] | None = None,
    leaderboard_path: str | Path = "models/artifacts/leaderboard.csv",
) -> str:
    """Log config, forecast/trading metrics, cumulative PnL plot, and artifacts to MLflow."""
    uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", "sqlite:///data/mlflow/mlruns.db"
    )
    if uri.startswith("sqlite:///"):
        db_file = Path(uri.removeprefix("sqlite:///"))
        db_file.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    raw_config = config.model_dump()
    if extra_params:
        raw_config["run"] = extra_params

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(sanitize_params(raw_config))

        # Log forecast KPIs
        for metric_name, metric_val in results.forecast_kpis.items():
            mlflow.log_metric(f"forecast.{metric_name}", float(metric_val))

        # Log per-strategy trading KPIs (skip NaN values such as guarded Sortino)
        for row in results.leaderboard.iter_rows(named=True):
            strat = str(row["strategy"])
            for col_name, col_val in row.items():
                if col_name == "strategy":
                    continue
                val_f = float(col_val)
                if math.isnan(val_f) or math.isinf(val_f):
                    continue
                mlflow.log_metric(f"{strat}.{col_name}", val_f)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            summary_payload = {
                "config": raw_config,
                "forecast_kpis": results.forecast_kpis,
                "leaderboard": results.leaderboard.to_dicts(),
            }
            summary_file = tmp_path / "summary.json"
            summary_file.write_text(
                json.dumps(summary_payload, indent=2, default=str),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(summary_file))

            plot_file = tmp_path / "cumulative_pnl.png"
            _plot_cumulative_pnl(results.dispatch_traces, plot_file)
            mlflow.log_artifact(str(plot_file))

        lb_file = Path(leaderboard_path)
        if lb_file.exists():
            mlflow.log_artifact(str(lb_file))

        run_id = run.info.run_id
        logger.info("Logged backtest run to MLflow (uri=%s, run_id=%s)", uri, run_id)
        return run_id
