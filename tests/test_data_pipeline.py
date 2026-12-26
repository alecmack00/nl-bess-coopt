"""Tests for synthetic market generation, API normalization, quality checks, and splitting."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.data.entsoe_client import EntsoeClient, normalize_to_15min_utc
from src.data.feature_pipeline import (
    DA_FEATURE_COLS,
    IMBALANCE_FEATURE_COLS,
    align_market_tables_duckdb,
    build_feature_dataset,
    split_chronological,
)
from src.data.quality_checks import DataQualityError, validate_market_dataframe
from src.data.synthetic_market import generate_synthetic_market_data
from src.data.tennet_client import TennetClient, parse_tennet_settlement_payload


def test_synthetic_market_determinism_and_invariants(tmp_path: Path) -> None:
    """Synthetic generator is deterministic and obeys TenneT single/dual pricing rules."""
    df_a = generate_synthetic_market_data(n_days=14, seed=42, output_dir=tmp_path)
    df_b = generate_synthetic_market_data(n_days=14, seed=42)

    assert df_a.equals(df_b)
    assert df_a.height == 14 * 96
    assert (tmp_path / "day_ahead.parquet").exists()
    assert (tmp_path / "imbalance.parquet").exists()

    validate_market_dataframe(df_a)

    # Single pricing states {-1, 0, 1} must have price_shortage == price_surplus
    single = df_a.filter(pl.col("regulation_state").is_in([-1, 0, 1]))
    assert single.height > 0
    assert np.allclose(
        single["price_shortage"].to_numpy(),
        single["price_surplus"].to_numpy(),
        atol=1e-9,
    )

    # Dual pricing state 2 must have strict price_shortage > price_surplus
    dual = df_a.filter(pl.col("regulation_state") == 2)
    assert dual.height > 0
    assert bool((dual["price_shortage"] > dual["price_surplus"]).all())


def test_quality_checks_catch_violations() -> None:
    """Quality checks must reject gaps, duplicates, NaNs, bad states, and price inversion."""
    valid_df = generate_synthetic_market_data(n_days=3, seed=7)
    validate_market_dataframe(valid_df)

    # 1. Timestamp gap (drop middle row)
    gapped = pl.concat([valid_df.slice(0, 10), valid_df.slice(11)])
    with pytest.raises(DataQualityError, match="strictly monotonic 15-minute"):
        validate_market_dataframe(gapped)

    # 2. Duplicate timestamp
    duplicated = pl.concat([valid_df.slice(0, 5), valid_df.slice(4, 1)])
    with pytest.raises(DataQualityError, match="Duplicate timestamps"):
        validate_market_dataframe(duplicated)

    # 3. NaN in critical column
    with_nan = valid_df.with_columns(
        pl.when(pl.arange(0, valid_df.height) == 2)
        .then(float("nan"))
        .otherwise(pl.col("price_da"))
        .alias("price_da")
    )
    with pytest.raises(DataQualityError, match="NaN values"):
        validate_market_dataframe(with_nan)

    # 4. Invalid regulation state
    bad_state = valid_df.with_columns(
        pl.when(pl.arange(0, valid_df.height) == 0)
        .then(pl.lit(99))
        .otherwise(pl.col("regulation_state"))
        .alias("regulation_state")
    )
    with pytest.raises(DataQualityError, match="Invalid regulation_state"):
        validate_market_dataframe(bad_state)

    # 5. Shortage < Surplus inversion
    inverted = valid_df.with_columns(
        pl.when(pl.arange(0, valid_df.height) == 0)
        .then(pl.col("price_surplus") - 10.0)
        .otherwise(pl.col("price_shortage"))
        .alias("price_shortage")
    )
    with pytest.raises(DataQualityError, match="price_shortage < price_surplus"):
        validate_market_dataframe(inverted)


def test_duckdb_alignment_and_feature_pipeline_and_split(tmp_path: Path) -> None:
    """DuckDB alignment, Polars feature engineering, and chronological split work end-to-end."""
    raw_df = generate_synthetic_market_data(n_days=30, seed=42, output_dir=tmp_path)
    da_df = pl.read_parquet(tmp_path / "day_ahead.parquet")
    imb_df = pl.read_parquet(tmp_path / "imbalance.parquet")

    aligned = align_market_tables_duckdb(da_df, imb_df)
    assert aligned.height == raw_df.height
    assert aligned["timestamp_utc"].equals(raw_df["timestamp_utc"])

    out_parquet = tmp_path / "market_features_15min.parquet"
    features_df = build_feature_dataset(aligned, output_path=out_parquet)
    assert out_parquet.exists()
    for col in [*DA_FEATURE_COLS, *IMBALANCE_FEATURE_COLS]:
        assert col in features_df.columns
        assert features_df[col].null_count() == 0

    split = split_chronological(features_df, train_days=12, val_days=5, test_days=5)
    assert split.train.height == 12 * 96
    assert split.val.height == 5 * 96
    assert split.test.height == 5 * 96
    assert split.train["timestamp_utc"].max() < split.val["timestamp_utc"].min()
    assert split.val["timestamp_utc"].max() < split.test["timestamp_utc"].min()


def test_entsoe_normalize_hourly_and_15min() -> None:
    """Pre-Oct-2025 hourly data forward-fills to 15-min with is_15min_native=False."""
    hourly_idx = pd.date_range("2025-09-01 00:00", periods=3, freq="1h", tz="UTC")
    hourly_series = pd.Series([50.0, 60.0, 70.0], index=hourly_idx)
    norm_hourly = normalize_to_15min_utc(
        hourly_series, value_col="price_da", mark_native_col="is_15min_native"
    )
    assert norm_hourly.height == 12
    assert bool((~norm_hourly["is_15min_native"]).all())
    assert norm_hourly["price_da"].to_list()[:4] == [50.0, 50.0, 50.0, 50.0]

    qtr_idx = pd.date_range("2025-10-02 00:00", periods=4, freq="15min", tz="UTC")
    qtr_series = pd.Series([80.0, 82.0, 85.0, 81.0], index=qtr_idx)
    norm_qtr = normalize_to_15min_utc(
        qtr_series, value_col="price_da", mark_native_col="is_15min_native"
    )
    assert norm_qtr.height == 4
    assert bool(norm_qtr["is_15min_native"].all())


def test_entsoe_client_raises_without_key(tmp_path: Path) -> None:
    """EntsoeClient raises a clear RuntimeError if API key is absent."""
    client = EntsoeClient(api_key="", cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match="ENTSOE_API_KEY"):
        client.fetch_market_fundamentals(
            datetime(2025, 10, 1, tzinfo=UTC),
            datetime(2025, 10, 2, tzinfo=UTC),
            use_cache=False,
        )


def test_tennet_client_parsing_caching_and_daily_cap(tmp_path: Path) -> None:
    """TenneT client parses payloads, uses Parquet cache, and enforces daily cap."""
    payload = {
        "Response": {
            "TimeSeries": [
                {
                    "Period": {
                        "Points": [
                            {
                                "timeInterval_start": "2025-10-01T00:00:00Z",
                                "shortage": 120.0,
                                "surplus": 90.0,
                                "regulation_state": 2,
                            },
                            {
                                "timeInterval_start": "2025-10-01T00:15:00Z",
                                "shortage": 85.0,
                                "surplus": 85.0,
                                "regulation_state": 1,
                            },
                        ]
                    }
                }
            ]
        }
    }
    parsed = parse_tennet_settlement_payload(payload)
    assert parsed.height == 2
    assert parsed["mid_price"].to_list() == pytest.approx([105.0, 85.0])

    client = TennetClient(
        api_key="test-key",
        cache_dir=tmp_path,
        rate_limit_rpm=60,
        daily_cap=1,
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = payload
    mock_resp.raise_for_status.return_value = None

    start = datetime(2025, 10, 1, 0, 0, tzinfo=UTC)
    end = datetime(2025, 10, 1, 1, 0, tzinfo=UTC)

    with patch(
        "src.data.tennet_client.requests.get", return_value=mock_resp
    ) as mock_get:
        df1 = client.fetch_settlement_prices(start, end, use_cache=True)
        # Second call with same window must hit Parquet cache without calling API
        df2 = client.fetch_settlement_prices(start, end, use_cache=True)
        assert mock_get.call_count == 1
        assert df1.equals(df2)

        # Uncached request exceeding daily_cap=1 must raise RuntimeError
        with pytest.raises(RuntimeError, match="daily API request cap"):
            client.fetch_settlement_prices(
                datetime(2025, 10, 2, 0, 0, tzinfo=UTC),
                datetime(2025, 10, 2, 1, 0, tzinfo=UTC),
                use_cache=False,
            )
