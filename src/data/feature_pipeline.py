"""Leakage-free Polars + DuckDB feature engineering and chronological splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from src.data.quality_checks import validate_market_dataframe
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Features known strictly before D-1 12:00 CET Day-Ahead gate closure
DA_FEATURE_COLS: list[str] = [
    "ptu_sin",
    "ptu_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "forecast_wind_mw",
    "forecast_solar_mw",
    "forecast_load_mw",
    "residual_load_mw",
    "residual_load_ramp_mw",
    "price_da_lag_d2",
    "price_da_lag_d7",
    "price_da_d2_daily_mean",
    "price_da_d2_daily_std",
    "price_da_d2_daily_min",
    "price_da_d2_daily_max",
]

# Features known at real-time decision PTU t (strictly lagged >= 2 PTUs for TenneT delay)
IMBALANCE_FEATURE_COLS: list[str] = [
    *DA_FEATURE_COLS,
    "price_da",
    "price_shortage_lag_2",
    "price_shortage_lag_3",
    "price_shortage_lag_4",
    "price_surplus_lag_2",
    "price_surplus_lag_3",
    "price_surplus_lag_4",
    "mid_price_lag_2",
    "mid_price_lag_3",
    "mid_price_lag_4",
    "imb_spread_lag_2",
    "imb_spread_lag_3",
    "imb_spread_lag_4",
    "imb_spread_roll4_mean_lag2",
    "imb_spread_roll4_std_lag2",
    "reg_state_lag_2",
    "reg_state_lag_3",
    "reg_state_lag_4",
]


@dataclass(frozen=True)
class ChronologicalSplit:
    """Strictly non-overlapping chronological Train / Val / Test DataFrames."""

    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame


def align_market_tables_duckdb(
    da_df: pl.DataFrame,
    imbalance_df: pl.DataFrame,
) -> pl.DataFrame:
    """Align Day-Ahead and TenneT imbalance tables on UTC timestamp using DuckDB."""
    con = duckdb.connect(database=":memory:")
    try:
        con.register("da_tbl", da_df.to_arrow())
        con.register("imb_tbl", imbalance_df.to_arrow())
        query = """
            SELECT
                da.timestamp_utc,
                da.price_da,
                da.is_15min_native,
                da.forecast_wind_mw,
                da.forecast_solar_mw,
                da.forecast_load_mw,
                da.actual_load_mw,
                da.net_cross_border_flow_mw,
                imb.price_shortage,
                imb.price_surplus,
                imb.mid_price,
                imb.regulation_state
            FROM da_tbl AS da
            INNER JOIN imb_tbl AS imb
                ON da.timestamp_utc = imb.timestamp_utc
            ORDER BY da.timestamp_utc ASC
        """
        arrow_table = con.sql(query).to_arrow_table()
    finally:
        con.close()

    aligned = pl.from_arrow(arrow_table)
    if not isinstance(aligned, pl.DataFrame):
        raise TypeError("Expected Polars DataFrame from DuckDB Arrow conversion.")
    return aligned.with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))


def build_feature_dataset(
    market_df: pl.DataFrame,
    timezone_local: str = "Europe/Amsterdam",
    output_path: str | Path | None = None,
    drop_warmup: bool = True,
) -> pl.DataFrame:
    """Engineer leakage-safe Day-Ahead and Imbalance features using Polars LazyFrames.

    Parameters
    ----------
    market_df:
        Validated 15-minute UTC market table.
    timezone_local:
        IANA timezone for local delivery day and diurnal encodings.
    output_path:
        Optional Parquet destination (e.g., `data/processed/market_features_15min.parquet`).
    drop_warmup:
        Whether to drop initial rows with null lag features (first 7 days = 672 PTUs).
    """
    validate_market_dataframe(market_df)

    # Local calendar date (Europe/Amsterdam) for gate-closure-safe D-2 daily stats
    base_lf = (
        market_df.lazy()
        .sort("timestamp_utc")
        .with_columns(
            pl.col("timestamp_utc")
            .dt.convert_time_zone(timezone_local)
            .alias("_ts_local")
        )
        .with_columns(
            pl.col("_ts_local").dt.date().alias("delivery_date_local"),
            (
                pl.col("_ts_local").dt.hour().cast(pl.Int32) * 4
                + (pl.col("_ts_local").dt.minute().cast(pl.Int32) // 15)
            ).alias("_ptu_of_day"),
            (pl.col("_ts_local").dt.weekday().cast(pl.Int32) - 1).alias("_dow"),
            pl.col("_ts_local").dt.ordinal_day().cast(pl.Int32).alias("_doy"),
        )
    )

    # D-2 daily Day-Ahead statistics: strictly shifted forward by +2 calendar days
    # so delivery day D only ever sees statistics from delivery day D-2.
    daily_stats_lf = (
        base_lf.group_by("delivery_date_local")
        .agg(
            pl.col("price_da").mean().alias("price_da_d2_daily_mean"),
            pl.col("price_da").std().fill_null(0.0).alias("price_da_d2_daily_std"),
            pl.col("price_da").min().alias("price_da_d2_daily_min"),
            pl.col("price_da").max().alias("price_da_d2_daily_max"),
        )
        .with_columns(
            (pl.col("delivery_date_local") + pl.duration(days=2)).alias(
                "delivery_date_local"
            )
        )
    )

    two_pi = 2.0 * np.pi
    enriched_lf = (
        base_lf.join(
            daily_stats_lf,
            on="delivery_date_local",
            how="left",
            maintain_order="left",
        )
        .sort("timestamp_utc")
        .with_columns(
            # Cyclical calendar encodings
            (pl.col("_ptu_of_day").cast(pl.Float64) * (two_pi / 96.0))
            .sin()
            .alias("ptu_sin"),
            (pl.col("_ptu_of_day").cast(pl.Float64) * (two_pi / 96.0))
            .cos()
            .alias("ptu_cos"),
            (pl.col("_dow").cast(pl.Float64) * (two_pi / 7.0)).sin().alias("dow_sin"),
            (pl.col("_dow").cast(pl.Float64) * (two_pi / 7.0)).cos().alias("dow_cos"),
            (pl.col("_doy").cast(pl.Float64) * (two_pi / 365.0)).sin().alias("doy_sin"),
            (pl.col("_doy").cast(pl.Float64) * (two_pi / 365.0)).cos().alias("doy_cos"),
            (pl.col("_dow") >= 5).cast(pl.Float64).alias("is_weekend"),
            # Exogenous residual load and ramp (known before gate closure)
            (
                pl.col("forecast_load_mw")
                - pl.col("forecast_wind_mw")
                - pl.col("forecast_solar_mw")
            ).alias("residual_load_mw"),
            # Historical DA price lags strictly before D-1 12:00 CET
            pl.col("price_da").shift(192).alias("price_da_lag_d2"),
            pl.col("price_da").shift(672).alias("price_da_lag_d7"),
            # Realized imbalance spread target (used only with >= 2 PTU lag as feature)
            (pl.col("mid_price") - pl.col("price_da")).alias("imb_spread"),
        )
        .with_columns(
            (pl.col("residual_load_mw") - pl.col("residual_load_mw").shift(1)).alias(
                "residual_load_ramp_mw"
            ),
            # Strictly lagged imbalance features (t-2, t-3, t-4)
            pl.col("price_shortage").shift(2).alias("price_shortage_lag_2"),
            pl.col("price_shortage").shift(3).alias("price_shortage_lag_3"),
            pl.col("price_shortage").shift(4).alias("price_shortage_lag_4"),
            pl.col("price_surplus").shift(2).alias("price_surplus_lag_2"),
            pl.col("price_surplus").shift(3).alias("price_surplus_lag_3"),
            pl.col("price_surplus").shift(4).alias("price_surplus_lag_4"),
            pl.col("mid_price").shift(2).alias("mid_price_lag_2"),
            pl.col("mid_price").shift(3).alias("mid_price_lag_3"),
            pl.col("mid_price").shift(4).alias("mid_price_lag_4"),
            pl.col("imb_spread").shift(2).alias("imb_spread_lag_2"),
            pl.col("imb_spread").shift(3).alias("imb_spread_lag_3"),
            pl.col("imb_spread").shift(4).alias("imb_spread_lag_4"),
            pl.col("imb_spread")
            .shift(2)
            .rolling_mean(window_size=4)
            .alias("imb_spread_roll4_mean_lag2"),
            pl.col("imb_spread")
            .shift(2)
            .rolling_std(window_size=4)
            .fill_null(0.0)
            .alias("imb_spread_roll4_std_lag2"),
            pl.col("regulation_state")
            .shift(2)
            .cast(pl.Float64)
            .alias("reg_state_lag_2"),
            pl.col("regulation_state")
            .shift(3)
            .cast(pl.Float64)
            .alias("reg_state_lag_3"),
            pl.col("regulation_state")
            .shift(4)
            .cast(pl.Float64)
            .alias("reg_state_lag_4"),
        )
        .drop(["_ts_local", "_ptu_of_day", "_dow", "_doy"])
    )

    if drop_warmup:
        enriched_lf = enriched_lf.drop_nulls(subset=IMBALANCE_FEATURE_COLS)

    result = enriched_lf.collect()
    validate_market_dataframe(
        result,
        critical_columns=[
            "timestamp_utc",
            "price_da",
            "price_shortage",
            "price_surplus",
            "mid_price",
            "regulation_state",
            *(IMBALANCE_FEATURE_COLS if drop_warmup else []),
        ],
    )

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        result.write_parquet(dest)
        logger.info(
            "Saved processed feature dataset (%d rows, %d cols) to %s",
            result.height,
            result.width,
            dest,
        )

    return result


def split_chronological(
    df: pl.DataFrame,
    train_days: int,
    val_days: int,
    test_days: int,
) -> ChronologicalSplit:
    """Split a 15-minute feature dataframe into strictly chronological Train/Val/Test.

    Slices from the end of `df` if extra rows are present, ensuring exact PTU
    counts (`days * 96`) and strict temporal ordering (`train < val < test`).
    """
    n_train = train_days * 96
    n_val = val_days * 96
    n_test = test_days * 96
    required = n_train + n_val + n_test

    if df.height < required:
        raise ValueError(
            f"Insufficient rows for chronological split: need {required} PTUs "
            f"({train_days}+{val_days}+{test_days} days), got {df.height}."
        )

    ordered = df.sort("timestamp_utc")
    trimmed = ordered.tail(required)

    train_df = trimmed.slice(0, n_train)
    val_df = trimmed.slice(n_train, n_val)
    test_df = trimmed.slice(n_train + n_val, n_test)

    if not (
        train_df["timestamp_utc"].max() < val_df["timestamp_utc"].min()
        and val_df["timestamp_utc"].max() < test_df["timestamp_utc"].min()
    ):
        raise ValueError("Chronological split boundary overlap detected.")

    return ChronologicalSplit(train=train_df, val=val_df, test=test_df)
