"""ENTSO-E Transparency Platform client for NL Day-Ahead prices and forecasts."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import polars as pl
from entsoe import EntsoePandasClient

from src.utils.logger import get_logger

logger = get_logger(__name__)

# EPEX SPOT NL transitioned Day-Ahead MTUs from 60-min to 15-min on 2025-10-01.
MTU_15MIN_CUTOFF_UTC = datetime(2025, 10, 1, 0, 0, tzinfo=UTC)


def normalize_to_15min_utc(
    series: pd.Series,
    value_col: str,
    mark_native_col: str | None = None,
) -> pl.DataFrame:
    """Convert a timezone-aware pandas Series to a 15-minute UTC Polars DataFrame.

    Hourly pre-Oct-2025 intervals are forward-filled onto a strict 15-minute UTC
    grid, with `is_15min_native` set to False for upsampled hourly periods and
    True for natively 15-minute intervals.
    """
    if series.empty:
        raise ValueError(f"Cannot normalize empty series for '{value_col}'.")

    idx = pd.DatetimeIndex(series.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")

    clean = pd.Series(series.to_numpy(dtype=float), index=idx, name=value_col)
    clean = clean[~clean.index.duplicated(keep="last")].sort_index()

    # Detect native resolution per timestamp based on interval spacing
    diffs = clean.index.to_series().diff().shift(-1)
    median_diff = diffs.dropna().median()
    is_hourly_input = pd.notna(median_diff) and median_diff >= pd.Timedelta(minutes=45)

    start_ts = clean.index.min().floor("15min")
    if is_hourly_input:
        end_ts = clean.index.max().floor("15min") + pd.Timedelta(minutes=45)
    else:
        end_ts = clean.index.max().floor("15min")

    grid = pd.date_range(start=start_ts, end=end_ts, freq="15min", tz="UTC")
    resampled = clean.reindex(grid).ffill(limit=3)

    result_dict: dict[str, object] = {
        "timestamp_utc": pl.Series(
            "timestamp_utc",
            resampled.index.to_pydatetime().tolist(),
            dtype=pl.Datetime("us", "UTC"),
        ),
        value_col: resampled.to_numpy(dtype=float),
    }

    if mark_native_col is not None:
        if is_hourly_input:
            native_flags = [False] * len(resampled)
        else:
            native_flags = [ts >= MTU_15MIN_CUTOFF_UTC for ts in resampled.index]
        result_dict[mark_native_col] = native_flags

    return pl.DataFrame(result_dict)


class EntsoeClient:
    """Cached ENTSO-E Transparency API client for the NL bidding zone."""

    def __init__(
        self,
        api_key: str | None = None,
        bidding_zone: str = "NL",
        cache_dir: str | Path = "data/raw/entsoe",
    ) -> None:
        self.api_key = api_key or os.getenv("ENTSOE_API_KEY")
        self.bidding_zone = bidding_zone
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client: EntsoePandasClient | None = None

    def _get_client(self) -> EntsoePandasClient:
        if not self.api_key or self.api_key == "your_entsoe_transparency_token_here":
            raise RuntimeError(
                "ENTSOE_API_KEY is missing or unset. Set ENTSOE_API_KEY in .env "
                "or run the pipeline with --synthetic."
            )
        if self._client is None:
            self._client = EntsoePandasClient(api_key=self.api_key)
        return self._client

    def fetch_market_fundamentals(
        self,
        start_utc: datetime,
        end_utc: datetime,
        use_cache: bool = True,
    ) -> pl.DataFrame:
        """Fetch and align NL Day-Ahead prices, wind/solar forecasts, and load."""
        start_ts = pd.Timestamp(start_utc).tz_convert("UTC")
        end_ts = pd.Timestamp(end_utc).tz_convert("UTC")
        cache_file = (
            self.cache_dir
            / f"{self.bidding_zone}_{start_ts.strftime('%Y%m%d')}_{end_ts.strftime('%Y%m%d')}.parquet"
        )
        if use_cache and cache_file.exists():
            logger.info("Loading cached ENTSO-E data from %s", cache_file)
            return pl.read_parquet(cache_file)

        client = self._get_client()
        logger.info(
            "Fetching ENTSO-E data for %s from %s to %s",
            self.bidding_zone,
            start_ts.isoformat(),
            end_ts.isoformat(),
        )

        da_series = client.query_day_ahead_prices(
            self.bidding_zone, start=start_ts, end=end_ts
        )
        da_df = normalize_to_15min_utc(
            da_series, value_col="price_da", mark_native_col="is_15min_native"
        )

        load_fcst = client.query_load_forecast(
            self.bidding_zone, start=start_ts, end=end_ts
        )
        if isinstance(load_fcst, pd.DataFrame):
            load_fcst = load_fcst.iloc[:, 0]
        load_fcst_df = normalize_to_15min_utc(load_fcst, value_col="forecast_load_mw")

        load_act = client.query_load(self.bidding_zone, start=start_ts, end=end_ts)
        if isinstance(load_act, pd.DataFrame):
            load_act = load_act.iloc[:, 0]
        load_act_df = normalize_to_15min_utc(load_act, value_col="actual_load_mw")

        ws_fcst = client.query_wind_and_solar_forecast(
            self.bidding_zone, start=start_ts, end=end_ts
        )
        solar_cols = [c for c in ws_fcst.columns if "solar" in str(c).lower()]
        wind_cols = [c for c in ws_fcst.columns if "wind" in str(c).lower()]
        solar_series = (
            ws_fcst[solar_cols].sum(axis=1)
            if solar_cols
            else pd.Series(0.0, index=ws_fcst.index)
        )
        wind_series = (
            ws_fcst[wind_cols].sum(axis=1)
            if wind_cols
            else pd.Series(0.0, index=ws_fcst.index)
        )
        solar_df = normalize_to_15min_utc(solar_series, value_col="forecast_solar_mw")
        wind_df = normalize_to_15min_utc(wind_series, value_col="forecast_wind_mw")

        merged = (
            da_df.join(wind_df, on="timestamp_utc", how="left")
            .join(solar_df, on="timestamp_utc", how="left")
            .join(load_fcst_df, on="timestamp_utc", how="left")
            .join(load_act_df, on="timestamp_utc", how="left")
            .with_columns(pl.lit(0.0).alias("net_cross_border_flow_mw"))
            .sort("timestamp_utc")
        )
        merged.write_parquet(cache_file)
        logger.info("Cached ENTSO-E data (%d rows) to %s", merged.height, cache_file)
        return merged
