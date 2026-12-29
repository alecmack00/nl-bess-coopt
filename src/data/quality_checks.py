"""Automated data quality checks for 15-minute Dutch market datasets."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

VALID_REGULATION_STATES = {-1, 0, 1, 2}

DEFAULT_CRITICAL_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "price_da",
    "forecast_wind_mw",
    "forecast_solar_mw",
    "forecast_load_mw",
    "price_shortage",
    "price_surplus",
    "mid_price",
    "regulation_state",
)


class DataQualityError(ValueError):
    """Raised when a market dataset violates schema or physical/market invariants."""


def validate_market_dataframe(
    df: pl.DataFrame,
    critical_columns: Sequence[str] = DEFAULT_CRITICAL_COLUMNS,
    check_imbalance_invariants: bool = True,
) -> None:
    """Validate timestamps, nulls, regulation states, and TenneT pricing invariants.

    Raises
    ------
    DataQualityError
        If any integrity check fails.
    """
    if df.is_empty():
        raise DataQualityError("Market dataframe is empty.")

    missing_cols = [col for col in critical_columns if col not in df.columns]
    if missing_cols:
        raise DataQualityError(f"Missing required columns: {missing_cols}")

    # 1. Zero nulls or NaNs in critical columns
    for col in critical_columns:
        null_count = df.select(pl.col(col).null_count()).item()
        if null_count > 0:
            raise DataQualityError(f"Column '{col}' contains {null_count} null values.")
        dtype = df.schema[col]
        if dtype in (pl.Float32, pl.Float64):
            nan_count = df.select(pl.col(col).is_nan().sum()).item()
            if nan_count > 0:
                raise DataQualityError(
                    f"Column '{col}' contains {nan_count} NaN values."
                )

    # 2. Strictly monotonic 15-minute UTC timestamps (no duplicates, no gaps)
    ts_dtype = df.schema["timestamp_utc"]
    if not isinstance(ts_dtype, pl.Datetime) or ts_dtype.time_zone != "UTC":
        raise DataQualityError(f"'timestamp_utc' must be UTC Datetime, got {ts_dtype}.")

    ts = df["timestamp_utc"]
    if ts.n_unique() != df.height:
        raise DataQualityError("Duplicate timestamps detected in 'timestamp_utc'.")

    if df.height > 1:
        diffs_us = ts.diff().drop_nulls().dt.total_microseconds()
        expected_us = 15 * 60 * 1_000_000
        if not bool((diffs_us == expected_us).all()):
            min_diff = diffs_us.min()
            max_diff = diffs_us.max()
            raise DataQualityError(
                "Timestamps are not strictly monotonic 15-minute intervals "
                f"(min step={min_diff}us, max step={max_diff}us, expected={expected_us}us)."
            )

    if not check_imbalance_invariants:
        return

    # 3. Valid TenneT regulation states in {-1, 0, 1, 2}
    observed_states = set(df["regulation_state"].unique().to_list())
    invalid_states = observed_states - VALID_REGULATION_STATES
    if invalid_states:
        raise DataQualityError(
            f"Invalid regulation_state values detected: {sorted(invalid_states)}."
        )

    # 4. TenneT settlement invariant: price_shortage >= price_surplus everywhere
    violations = df.filter(pl.col("price_shortage") < pl.col("price_surplus") - 1e-9)
    if violations.height > 0:
        raise DataQualityError(
            f"Found {violations.height} PTUs where price_shortage < price_surplus."
        )
