"""Deterministic synthetic Dutch 15-minute Day-Ahead and TenneT imbalance generator."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Markov transition matrix for TenneT regulation states: [-1, 0, +1, 2]
_REG_STATES = np.array([-1, 0, 1, 2], dtype=np.int64)
_TRANSITION_MATRIX = np.array(
    [
        [0.62, 0.14, 0.14, 0.10],  # from -1 (surplus)
        [0.24, 0.42, 0.24, 0.10],  # from  0 (balanced)
        [0.14, 0.14, 0.62, 0.10],  # from +1 (shortage)
        [0.28, 0.14, 0.28, 0.30],  # from  2 (dual pricing)
    ],
    dtype=np.float64,
)


def _simulate_ar1(
    rng: np.random.Generator,
    n_steps: int,
    phi: float,
    sigma: float,
    mean: float = 0.0,
) -> np.ndarray:
    """Simulate a stationary AR(1) process."""
    out = np.empty(n_steps, dtype=np.float64)
    innov_scale = sigma * np.sqrt(max(1.0 - phi**2, 1e-6))
    out[0] = mean + rng.normal(0.0, sigma)
    for idx in range(1, n_steps):
        out[idx] = mean + phi * (out[idx - 1] - mean) + rng.normal(0.0, innov_scale)
    return out


def _simulate_markov_reg_states(
    rng: np.random.Generator,
    n_steps: int,
) -> np.ndarray:
    """Simulate Markov-switching TenneT regulation states in {-1, 0, 1, 2}."""
    state_indices = np.empty(n_steps, dtype=np.int64)
    state_indices[0] = int(rng.choice(4, p=[0.30, 0.25, 0.30, 0.15]))
    cdf = np.cumsum(_TRANSITION_MATRIX, axis=1)
    draws = rng.random(n_steps)
    for idx in range(1, n_steps):
        prev_idx = state_indices[idx - 1]
        state_indices[idx] = int(np.searchsorted(cdf[prev_idx], draws[idx]))
    return _REG_STATES[state_indices]


def generate_synthetic_market_data(
    n_days: int,
    seed: int = 42,
    start_utc: datetime | None = None,
    output_dir: str | Path | None = None,
) -> pl.DataFrame:
    """Generate deterministic 15-minute Dutch DA and TenneT imbalance market data.

    Parameters
    ----------
    n_days:
        Number of 24-hour UTC days (96 PTUs/day) to generate.
    seed:
        Deterministic seed for the NumPy Generator.
    start_utc:
        Start timestamp in UTC (default: 2025-10-01 00:00:00+00:00, aligned with
        the EPEX SPOT NL 15-minute MTU go-live).
    output_dir:
        Optional directory to write partitioned Parquet files
        (`day_ahead.parquet` and `imbalance.parquet`).

    Returns
    -------
    pl.DataFrame
        Combined 15-minute UTC market table with Day-Ahead prices, exogenous
        forecasts, and TenneT single/dual imbalance settlement prices.
    """
    if n_days < 1:
        raise ValueError(f"n_days must be >= 1, got {n_days}.")

    rng = np.random.default_rng(seed)
    n_ptus = n_days * 96
    start = start_utc or datetime(2025, 10, 1, 0, 0, tzinfo=UTC)
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    else:
        start = start.astimezone(UTC)

    timestamps = [start + timedelta(minutes=15 * i) for i in range(n_ptus)]
    ts_series = pl.Series("timestamp_utc", timestamps, dtype=pl.Datetime("us", "UTC"))

    # Local Europe/Amsterdam time components for realistic diurnal/weekly patterns
    local_ts = ts_series.dt.convert_time_zone("Europe/Amsterdam")
    hour_float = (
        local_ts.dt.hour().to_numpy().astype(np.float64)
        + local_ts.dt.minute().to_numpy().astype(np.float64) / 60.0
    )
    day_of_week = local_ts.dt.weekday().to_numpy()  # 1=Mon .. 7=Sun
    day_of_year = local_ts.dt.ordinal_day().to_numpy().astype(np.float64)
    is_weekend = (day_of_week >= 6).astype(np.float64)

    # 1. Exogenous fundamentals (MW)
    # Dutch wind: synoptic AR(1) weather swings between 500 and 7500 MW
    wind_ar = _simulate_ar1(rng, n_ptus, phi=0.985, sigma=1650.0, mean=3200.0)
    forecast_wind_mw = np.clip(wind_ar, 300.0, 8000.0)

    # Dutch solar: clear-sky bell curve peaking around 13:00 CET + cloudiness AR(1)
    seasonal_solar = 0.55 + 0.45 * np.cos(2.0 * np.pi * (day_of_year - 172.0) / 365.0)
    diurnal_solar = np.maximum(0.0, np.sin(np.pi * (hour_float - 6.0) / 14.0)) ** 1.4
    cloud_factor = np.clip(
        _simulate_ar1(rng, n_ptus, phi=0.95, sigma=0.22, mean=0.78), 0.15, 1.05
    )
    forecast_solar_mw = np.clip(
        9500.0 * seasonal_solar * diurnal_solar * cloud_factor, 0.0, 10500.0
    )

    # Dutch load: morning ramp (07:00-10:00), midday plateau, evening peak (17:00-21:00)
    morning_bump = 1800.0 * np.exp(-0.5 * ((hour_float - 9.0) / 2.0) ** 2)
    evening_bump = 2400.0 * np.exp(-0.5 * ((hour_float - 18.5) / 2.2) ** 2)
    night_trough = -2100.0 * np.exp(-0.5 * ((hour_float - 3.5) / 2.4) ** 2)
    weekend_drop = -1400.0 * is_weekend
    load_noise = _simulate_ar1(rng, n_ptus, phi=0.94, sigma=450.0, mean=0.0)
    forecast_load_mw = np.clip(
        13200.0
        + morning_bump
        + evening_bump
        + night_trough
        + weekend_drop
        + load_noise,
        8000.0,
        20000.0,
    )
    actual_load_mw = np.clip(
        forecast_load_mw + _simulate_ar1(rng, n_ptus, phi=0.80, sigma=280.0, mean=0.0),
        7500.0,
        21000.0,
    )
    net_cross_border_flow_mw = _simulate_ar1(
        rng, n_ptus, phi=0.92, sigma=900.0, mean=250.0
    )

    # 2. Day-Ahead EPEX SPOT NL prices (EUR/MWh)
    residual_load_gw = (
        forecast_load_mw - forecast_wind_mw - forecast_solar_mw
    ) / 1000.0
    da_ar_residual = _simulate_ar1(rng, n_ptus, phi=0.90, sigma=14.0, mean=0.0)
    morning_premium = 18.0 * np.exp(-0.5 * ((hour_float - 8.25) / 1.4) ** 2)
    evening_premium = 34.0 * np.exp(-0.5 * ((hour_float - 19.0) / 1.6) ** 2)
    solar_dip = (
        -24.0
        * np.exp(-0.5 * ((hour_float - 13.0) / 1.8) ** 2)
        * (forecast_solar_mw / 6000.0)
    )
    # Occasional midday negative price events under high renewables + low load
    high_re_surplus = np.maximum(0.0, 4.5 - residual_load_gw)
    price_da = (
        28.0
        + 7.2 * residual_load_gw
        + morning_premium
        + evening_premium
        + solar_dip
        - 16.0 * high_re_surplus
        + da_ar_residual
    )
    price_da = np.clip(price_da, -120.0, 450.0)

    # 3. TenneT Imbalance settlement prices (verrekenprijzen)
    reg_state = _simulate_markov_reg_states(rng, n_ptus)
    load_error_gw = (actual_load_mw - forecast_load_mw) / 1000.0

    # Heavy-tailed Student-t magnitudes (df=3.5) for realistic imbalance spikes
    heavy_pos = np.abs(rng.standard_t(df=3.5, size=n_ptus))
    heavy_neg = np.abs(rng.standard_t(df=3.5, size=n_ptus))

    price_shortage = np.empty(n_ptus, dtype=np.float64)
    price_surplus = np.empty(n_ptus, dtype=np.float64)

    for idx in range(n_ptus):
        da_p = price_da[idx]
        state = reg_state[idx]
        err_term = 12.0 * load_error_gw[idx]

        if state == -1:
            # Downward regulation (surplus): single price below DA
            spread = -np.clip(18.0 + 38.0 * heavy_neg[idx] - err_term, 5.0, 250.0)
            single_p = da_p + spread
            price_shortage[idx] = single_p
            price_surplus[idx] = single_p
        elif state == 1:
            # Upward regulation (shortage): single price above DA
            spread = np.clip(22.0 + 52.0 * heavy_pos[idx] + err_term, 5.0, 600.0)
            single_p = da_p + spread
            price_shortage[idx] = single_p
            price_surplus[idx] = single_p
        elif state == 0:
            # Balanced: single price close to DA
            spread = float(rng.normal(0.0, 6.0)) + 0.3 * err_term
            single_p = da_p + np.clip(spread, -25.0, 25.0)
            price_shortage[idx] = single_p
            price_surplus[idx] = single_p
        else:
            # State 2: Dual pricing — strict invariant price_shortage > price_surplus
            up_spread = np.clip(28.0 + 48.0 * heavy_pos[idx], 10.0, 600.0)
            down_spread = np.clip(22.0 + 34.0 * heavy_neg[idx], 10.0, 250.0)
            price_shortage[idx] = da_p + up_spread
            price_surplus[idx] = da_p - down_spread

    mid_price = 0.5 * (price_shortage + price_surplus)

    df = pl.DataFrame(
        {
            "timestamp_utc": ts_series,
            "price_da": np.round(price_da, 4),
            "is_15min_native": np.ones(n_ptus, dtype=bool),
            "forecast_wind_mw": np.round(forecast_wind_mw, 2),
            "forecast_solar_mw": np.round(forecast_solar_mw, 2),
            "forecast_load_mw": np.round(forecast_load_mw, 2),
            "actual_load_mw": np.round(actual_load_mw, 2),
            "net_cross_border_flow_mw": np.round(net_cross_border_flow_mw, 2),
            "price_shortage": np.round(price_shortage, 4),
            "price_surplus": np.round(price_surplus, 4),
            "mid_price": np.round(mid_price, 4),
            "regulation_state": reg_state,
        }
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        da_cols = [
            "timestamp_utc",
            "price_da",
            "is_15min_native",
            "forecast_wind_mw",
            "forecast_solar_mw",
            "forecast_load_mw",
            "actual_load_mw",
            "net_cross_border_flow_mw",
        ]
        imb_cols = [
            "timestamp_utc",
            "price_shortage",
            "price_surplus",
            "mid_price",
            "regulation_state",
        ]
        df.select(da_cols).write_parquet(out_path / "day_ahead.parquet")
        df.select(imb_cols).write_parquet(out_path / "imbalance.parquet")
        logger.info(
            "Wrote synthetic market Parquet files (%d PTUs, %d days) to %s",
            n_ptus,
            n_days,
            out_path,
        )

    return df
