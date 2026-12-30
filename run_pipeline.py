"""Unified CLI entrypoint for nl-bess-coopt ingestion, training, backtest, and serving."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

from src.backtest.simulator import BacktestResults, run_walk_forward_backtest
from src.data.entsoe_client import EntsoeClient
from src.data.feature_pipeline import (
    align_market_tables_duckdb,
    build_feature_dataset,
    split_chronological,
)
from src.data.synthetic_market import generate_synthetic_market_data
from src.data.tennet_client import TennetClient
from src.forecasting.da_price_model import DayAheadQuantileForecaster
from src.forecasting.imbalance_model import ImbalanceRegimeForecaster
from src.tracking.mlflow_logger import log_backtest_to_mlflow
from src.utils.config_parser import AppConfig, load_all_configs
from src.utils.logger import get_logger, set_global_seed

logger = get_logger("nl_bess_coopt.pipeline")

WARMUP_DAYS = 8
DA_CHECKPOINT = Path("models/checkpoints/da_forecaster.joblib")
IMB_CHECKPOINT = Path("models/checkpoints/imbalance_forecaster.joblib")


def _split_day_counts(config: AppConfig, quick: bool) -> tuple[int, int, int]:
    if quick:
        return (
            config.data.quick_train_days,
            config.data.quick_val_days,
            config.data.quick_test_days,
        )
    return (
        config.data.train_days,
        config.data.val_days,
        config.data.test_days,
    )


def run_ingest(
    config: AppConfig,
    synthetic: bool,
    quick: bool,
) -> pl.DataFrame:
    """Ingest synthetic or live Dutch market data and build leakage-free features."""
    train_days, val_days, test_days = _split_day_counts(config, quick=quick)
    total_days = train_days + val_days + test_days + WARMUP_DAYS

    raw_dir = Path(config.data.raw_dir)
    processed_path = Path(config.data.processed_dir) / "market_features_15min.parquet"

    if synthetic:
        logger.info(
            "Generating synthetic Dutch 15-min market data (%d total days incl. warmup)",
            total_days,
        )
        raw_df = generate_synthetic_market_data(
            n_days=total_days,
            seed=config.data.random_seed,
            output_dir=raw_dir / "synthetic",
        )
    else:
        end_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        start_utc = end_utc - timedelta(days=total_days)
        entsoe = EntsoeClient(
            bidding_zone=config.data.bidding_zone,
            cache_dir=raw_dir / "entsoe",
        )
        tennet = TennetClient(
            cache_dir=raw_dir / "tennet",
            rate_limit_rpm=config.data.tennet_rate_limit_rpm,
            daily_cap=config.data.tennet_daily_cap,
        )
        da_df = entsoe.fetch_market_fundamentals(start_utc, end_utc)
        imb_df = tennet.fetch_settlement_prices(start_utc, end_utc)
        raw_df = align_market_tables_duckdb(da_df, imb_df)

    features_df = build_feature_dataset(
        raw_df,
        timezone_local=config.data.timezone_local,
        output_path=processed_path,
        drop_warmup=True,
    )
    return features_df


def run_train(
    config: AppConfig,
    quick: bool,
    features_df: pl.DataFrame | None = None,
) -> tuple[DayAheadQuantileForecaster, ImbalanceRegimeForecaster]:
    """Train Day-Ahead CQR quantile forecaster and Imbalance regime/spread forecaster."""
    processed_path = Path(config.data.processed_dir) / "market_features_15min.parquet"
    df = features_df if features_df is not None else pl.read_parquet(processed_path)

    train_days, val_days, test_days = _split_day_counts(config, quick=quick)
    split = split_chronological(
        df, train_days=train_days, val_days=val_days, test_days=test_days
    )

    da_model = DayAheadQuantileForecaster(config=config.forecast, quick=quick)
    da_model.fit(split.train, split.val)
    da_model.save(DA_CHECKPOINT)

    imb_model = ImbalanceRegimeForecaster(config=config.forecast, quick=quick)
    imb_model.fit(split.train)
    imb_model.save(IMB_CHECKPOINT)

    return da_model, imb_model


def _format_leaderboard_table(leaderboard_df: pl.DataFrame) -> str:
    """Format leaderboard Polars DataFrame as a clean fixed-width ASCII table."""
    cols = [
        ("strategy", "Strategy", "<28"),
        ("total_net_pnl_eur", "Net PnL (EUR)", ">13"),
        ("annualized_eur_per_mw_yr", "EUR/MW/yr", ">11"),
        ("da_oracle_capture_pct", "DA Cap (%)", ">10"),
        ("full_oracle_capture_pct", "Full Cap (%)", ">12"),
        ("daily_sharpe", "Sharpe", ">7"),
        ("daily_sortino", "Sortino", ">8"),
        ("max_drawdown_eur", "MtM DD (EUR)", ">12"),
        ("avg_daily_cycles", "Cycles/Day", ">10"),
        ("avg_solver_ms", "Solver (ms)", ">11"),
    ]
    header = " | ".join(f"{label:{spec}}" for _, label, spec in cols)
    sep = "-" * len(header)
    lines = ["", "DUTCH BESS CO-OPTIMIZATION LEADERBOARD", sep, header, sep]
    for row in leaderboard_df.iter_rows(named=True):
        cells: list[str] = []
        for key, _, spec in cols:
            val = row[key]
            if isinstance(val, float):
                if math.isnan(val):
                    formatted = "N/A"
                elif "cycles" in key or "sharpe" in key or "sortino" in key:
                    formatted = f"{val:.3f}"
                else:
                    formatted = f"{val:,.2f}"
                cells.append(f"{formatted:{spec}}")
            else:
                cells.append(f"{val!s:{spec}}")
        lines.append(" | ".join(cells))
    lines.append(sep)
    return "\n".join(lines)


def run_backtest(
    config: AppConfig,
    quick: bool,
    synthetic: bool,
    features_df: pl.DataFrame | None = None,
    da_model: DayAheadQuantileForecaster | None = None,
    imb_model: ImbalanceRegimeForecaster | None = None,
) -> BacktestResults:
    """Execute walk-forward backtest on Test split, log to MLflow, and print summary."""
    processed_path = Path(config.data.processed_dir) / "market_features_15min.parquet"
    df = features_df if features_df is not None else pl.read_parquet(processed_path)

    train_days, val_days, test_days = _split_day_counts(config, quick=quick)
    split = split_chronological(
        df, train_days=train_days, val_days=val_days, test_days=test_days
    )

    da_forecaster = (
        da_model
        if da_model is not None
        else DayAheadQuantileForecaster.load(DA_CHECKPOINT)
    )
    imb_forecaster = (
        imb_model
        if imb_model is not None
        else ImbalanceRegimeForecaster.load(IMB_CHECKPOINT)
    )

    da_preds = da_forecaster.predict(split.test)
    imb_preds = imb_forecaster.predict(split.test)

    results = run_walk_forward_backtest(
        test_df=split.test,
        da_preds=da_preds,
        imb_preds=imb_preds,
        config=config,
    )

    run_name = f"backtest_{'quick' if quick else 'full'}_{'synthetic' if synthetic else 'live'}"
    log_backtest_to_mlflow(
        results=results,
        config=config,
        run_name=run_name,
        extra_params={"quick": quick, "synthetic": synthetic},
    )

    print(_format_leaderboard_table(results.leaderboard))
    print(
        f"Forecast Diagnostics | Conformal Coverage: {results.forecast_kpis['conformal_coverage_pct']:.2f}% | "
        f"CQR Band Width: {results.forecast_kpis['cqr_band_width_eur_mwh']:.2f} EUR/MWh | "
        f"Mean Pinball: {results.forecast_kpis['mean_pinball_loss']:.4f} | "
        f"Reg-State Macro-F1: {results.forecast_kpis['reg_state_macro_f1']:.4f} | "
        f"State-2 Recall: {results.forecast_kpis['reg_state_2_recall'] * 100.0:.2f}% | "
        f"Brier: {results.forecast_kpis['reg_state_brier_score']:.4f}"
    )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="nl-bess-coopt: Dutch BESS Day-Ahead and Imbalance Co-Optimization Pipeline"
    )
    parser.add_argument(
        "--stage",
        choices=["ingest", "train", "backtest", "all", "serve"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic Dutch 15-minute market data.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run compact quick-mode window and lighter tree ensemble (<60s dry run).",
    )
    parser.add_argument(
        "--config-dir",
        default="configs",
        help="Directory containing YAML configuration files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    config = load_all_configs(args.config_dir)
    set_global_seed(config.data.random_seed)

    if args.stage == "serve":
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "dashboard/app.py",
            "--server.port=8501",
        ]
        logger.info("Launching Streamlit dashboard: %s", " ".join(cmd))
        return subprocess.call(cmd)

    features_df: pl.DataFrame | None = None
    da_model: DayAheadQuantileForecaster | None = None
    imb_model: ImbalanceRegimeForecaster | None = None

    if args.stage in ("ingest", "all"):
        features_df = run_ingest(config, synthetic=args.synthetic, quick=args.quick)
    if args.stage in ("train", "all"):
        da_model, imb_model = run_train(
            config, quick=args.quick, features_df=features_df
        )
    if args.stage in ("backtest", "all"):
        run_backtest(
            config,
            quick=args.quick,
            synthetic=args.synthetic,
            features_df=features_df,
            da_model=da_model,
            imb_model=imb_model,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
