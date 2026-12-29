"""TenneT Developer Portal API client for Dutch imbalance settlement prices."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import requests

from src.utils.logger import get_logger

logger = get_logger(__name__)

TENNET_SETTLEMENT_URL = "https://api.tennet.eu/publications/v1/settlement-prices"


def parse_tennet_settlement_payload(payload: dict[str, Any]) -> pl.DataFrame:
    """Normalize TenneT settlement-prices JSON payload into standard 15-min UTC schema."""
    records: list[dict[str, Any]] = []
    response_root = payload.get("Response", payload)
    time_series_list = response_root.get("TimeSeries", [])

    for series in time_series_list:
        period = series.get("Period", {})
        points = period.get("Points", [])
        for point in points:
            ts_raw = point.get("timeInterval_start") or point.get("timestamp_utc")
            if ts_raw is None:
                continue
            ts = datetime.fromisoformat(str(ts_raw)).astimezone(UTC)
            shortage = float(point.get("shortage", point.get("price_shortage", 0.0)))
            surplus = float(point.get("surplus", point.get("price_surplus", shortage)))
            # Enforce TenneT dual-pricing invariant: shortage >= surplus
            if shortage < surplus:
                shortage, surplus = surplus, shortage
            reg_state = int(point.get("regulation_state", point.get("reg_state", 0)))
            records.append(
                {
                    "timestamp_utc": ts,
                    "price_shortage": shortage,
                    "price_surplus": surplus,
                    "mid_price": 0.5 * (shortage + surplus),
                    "regulation_state": reg_state,
                }
            )

    if not records:
        return pl.DataFrame(
            schema={
                "timestamp_utc": pl.Datetime("us", "UTC"),
                "price_shortage": pl.Float64,
                "price_surplus": pl.Float64,
                "mid_price": pl.Float64,
                "regulation_state": pl.Int64,
            }
        )

    return (
        pl.DataFrame(records)
        .with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))
        .unique(subset=["timestamp_utc"], keep="last")
        .sort("timestamp_utc")
    )


class TennetClient:
    """Rate-limited, Parquet-cached TenneT settlement-prices API client."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: str | Path = "data/raw/tennet",
        rate_limit_rpm: int = 4,
        daily_cap: int = 20,
        base_url: str = TENNET_SETTLEMENT_URL,
    ) -> None:
        self.api_key = api_key or os.getenv("TENNET_API_KEY")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = 60.0 / max(rate_limit_rpm, 1)
        self.daily_cap = daily_cap
        self.base_url = base_url
        self._requests_today = 0
        self._last_request_monotonic: float | None = None

    def _enforce_rate_limit(self) -> None:
        if self._requests_today >= self.daily_cap:
            raise RuntimeError(
                f"TenneT daily API request cap ({self.daily_cap}) reached. "
                "Use cached Parquet chunks or retry tomorrow."
            )
        if self._last_request_monotonic is not None:
            elapsed = time.monotonic() - self._last_request_monotonic
            wait_sec = self.min_interval_sec - elapsed
            if wait_sec > 0:
                logger.info("Respecting TenneT rate limit: sleeping %.2fs", wait_sec)
                time.sleep(wait_sec)

    def fetch_settlement_prices(
        self,
        start_utc: datetime,
        end_utc: datetime,
        use_cache: bool = True,
    ) -> pl.DataFrame:
        """Fetch TenneT 15-minute settlement prices with caching and rate-limiting."""
        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        cache_file = (
            self.cache_dir
            / f"tennet_{start.strftime('%Y%m%dT%H%M')}_{end.strftime('%Y%m%dT%H%M')}.parquet"
        )
        if use_cache and cache_file.exists():
            logger.info("Loading cached TenneT settlement prices from %s", cache_file)
            return pl.read_parquet(cache_file)

        if not self.api_key or self.api_key == "your_tennet_developer_portal_key_here":
            raise RuntimeError(
                "TENNET_API_KEY is missing or unset. Set TENNET_API_KEY in .env "
                "or run the pipeline with --synthetic."
            )

        self._enforce_rate_limit()

        headers = {
            "apikey": self.api_key,
            "Accept": "application/json",
        }
        params = {
            "date_from": start.strftime("%d-%m-%Y %H:%M:%S"),
            "date_to": end.strftime("%d-%m-%Y %H:%M:%S"),
        }
        logger.info(
            "Requesting TenneT settlement prices from %s to %s",
            params["date_from"],
            params["date_to"],
        )
        response = requests.get(
            self.base_url,
            headers=headers,
            params=params,
            timeout=30,
        )
        self._last_request_monotonic = time.monotonic()
        self._requests_today += 1
        response.raise_for_status()

        df = parse_tennet_settlement_payload(response.json())
        df.write_parquet(cache_file)
        logger.info(
            "Cached TenneT settlement prices (%d rows) to %s", df.height, cache_file
        )
        return df
