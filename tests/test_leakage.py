"""Critical anti-leakage proofs for Day-Ahead gate closure and TenneT settlement lags."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.data.feature_pipeline import (
    DA_FEATURE_COLS,
    IMBALANCE_FEATURE_COLS,
    build_feature_dataset,
)
from src.data.synthetic_market import generate_synthetic_market_data


def test_day_ahead_features_zero_leakage_from_delivery_day_and_d_minus_1() -> None:
    """Perturbing price_da on delivery day D (or D-1) must not alter day D DA features."""
    raw_df = generate_synthetic_market_data(n_days=20, seed=101)
    baseline = build_feature_dataset(raw_df, drop_warmup=True)

    # Pick a target delivery day strictly after the 7-day lag warmup
    unique_dates = baseline["delivery_date_local"].unique().sort().to_list()
    target_date = unique_dates[5]
    prev_date = unique_dates[4]

    # Map local delivery dates onto raw_df to perturb target_date and prev_date
    raw_with_date = raw_df.with_columns(
        pl.col("timestamp_utc")
        .dt.convert_time_zone("Europe/Amsterdam")
        .dt.date()
        .alias("_delivery_date_local")
    )

    perturbed_raw = raw_with_date.with_columns(
        pl.when(pl.col("_delivery_date_local").is_in([target_date, prev_date]))
        .then(pl.col("price_da") + 750.0)
        .otherwise(pl.col("price_da"))
        .alias("price_da")
    ).drop("_delivery_date_local")

    perturbed = build_feature_dataset(perturbed_raw, drop_warmup=True)

    base_day = (
        baseline.filter(pl.col("delivery_date_local") == target_date)
        .select(DA_FEATURE_COLS)
        .to_numpy()
    )
    pert_day = (
        perturbed.filter(pl.col("delivery_date_local") == target_date)
        .select(DA_FEATURE_COLS)
        .to_numpy()
    )

    assert base_day.shape[0] >= 92  # DST-safe full delivery day
    assert np.array_equal(base_day, pert_day)


def test_imbalance_features_zero_leakage_from_t_and_t_minus_1() -> None:
    """Perturbing imbalance prices/states at PTU t and t-1 must not alter row t features."""
    raw_df = generate_synthetic_market_data(n_days=15, seed=202)
    baseline = build_feature_dataset(raw_df, drop_warmup=True)

    # Choose a target timestamp well inside the post-warmup dataset
    target_idx_post = 200
    target_ts = baseline["timestamp_utc"][target_idx_post]
    prev_ts = baseline["timestamp_utc"][target_idx_post - 1]

    perturbed_raw = raw_df.with_columns(
        pl.when(pl.col("timestamp_utc").is_in([target_ts, prev_ts]))
        .then(pl.col("price_shortage") + 999.0)
        .otherwise(pl.col("price_shortage"))
        .alias("price_shortage"),
        pl.when(pl.col("timestamp_utc").is_in([target_ts, prev_ts]))
        .then(pl.col("price_surplus") - 444.0)
        .otherwise(pl.col("price_surplus"))
        .alias("price_surplus"),
        pl.when(pl.col("timestamp_utc").is_in([target_ts, prev_ts]))
        .then(pl.col("mid_price") + 277.5)
        .otherwise(pl.col("mid_price"))
        .alias("mid_price"),
        pl.when(pl.col("timestamp_utc").is_in([target_ts, prev_ts]))
        .then(pl.lit(2))
        .otherwise(pl.col("regulation_state"))
        .alias("regulation_state"),
    )

    perturbed = build_feature_dataset(perturbed_raw, drop_warmup=True)

    base_row = (
        baseline.filter(pl.col("timestamp_utc") == target_ts)
        .select(IMBALANCE_FEATURE_COLS)
        .to_numpy()
    )
    pert_row = (
        perturbed.filter(pl.col("timestamp_utc") == target_ts)
        .select(IMBALANCE_FEATURE_COLS)
        .to_numpy()
    )

    assert base_row.shape == (1, len(IMBALANCE_FEATURE_COLS))
    assert np.array_equal(base_row, pert_row)
