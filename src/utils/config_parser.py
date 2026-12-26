"""Pydantic v2 configuration schemas and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BatteryConfig(BaseModel):
    """Physical and economic parameters of the grid-scale BESS asset."""

    model_config = ConfigDict(extra="forbid")

    power_mw: float = Field(..., gt=0.0)
    capacity_mwh: float = Field(..., gt=0.0)
    dt_hours: float = Field(..., gt=0.0, le=1.0)
    soc_min_frac: float = Field(..., ge=0.0, lt=1.0)
    soc_max_frac: float = Field(..., gt=0.0, le=1.0)
    soc_init_frac: float = Field(..., ge=0.0, le=1.0)
    eta_charge: float = Field(..., gt=0.0, le=1.0)
    eta_discharge: float = Field(..., gt=0.0, le=1.0)
    degradation_cost_eur_per_mwh: float = Field(..., ge=0.0)
    max_daily_cycles: float = Field(..., gt=0.0)

    @model_validator(mode="after")
    def validate_soc_bounds(self) -> BatteryConfig:
        if self.soc_min_frac >= self.soc_max_frac:
            raise ValueError(
                f"soc_min_frac ({self.soc_min_frac}) must be strictly less than "
                f"soc_max_frac ({self.soc_max_frac})."
            )
        if not (self.soc_min_frac <= self.soc_init_frac <= self.soc_max_frac):
            raise ValueError(
                f"soc_init_frac ({self.soc_init_frac}) must lie within "
                f"[{self.soc_min_frac}, {self.soc_max_frac}]."
            )
        return self

    @property
    def soc_min_mwh(self) -> float:
        return self.capacity_mwh * self.soc_min_frac

    @property
    def soc_max_mwh(self) -> float:
        return self.capacity_mwh * self.soc_max_frac

    @property
    def soc_init_mwh(self) -> float:
        return self.capacity_mwh * self.soc_init_frac

    @property
    def usable_capacity_mwh(self) -> float:
        return self.soc_max_mwh - self.soc_min_mwh


class DataConfig(BaseModel):
    """Market ingestion, timezone, and chronological split configuration."""

    model_config = ConfigDict(extra="forbid")

    bidding_zone: str = Field(..., min_length=2)
    timezone_local: str = Field(..., min_length=1)
    storage_tz: str = Field(..., min_length=1)
    gate_closure_hour_cet: int = Field(..., ge=0, le=23)
    tennet_rate_limit_rpm: int = Field(..., ge=1)
    tennet_daily_cap: int = Field(..., ge=1)
    raw_dir: str = Field(..., min_length=1)
    processed_dir: str = Field(..., min_length=1)
    train_days: int = Field(..., ge=1)
    val_days: int = Field(..., ge=1)
    test_days: int = Field(..., ge=1)
    quick_train_days: int = Field(..., ge=1)
    quick_val_days: int = Field(..., ge=1)
    quick_test_days: int = Field(..., ge=1)
    random_seed: int = Field(..., ge=0)


class LGBMParams(BaseModel):
    """Hyperparameters for LightGBM forecasting models."""

    model_config = ConfigDict(extra="forbid")

    n_estimators: int = Field(..., ge=1)
    learning_rate: float = Field(..., gt=0.0, le=1.0)
    num_leaves: int = Field(..., ge=2)
    min_child_samples: int = Field(..., ge=1)
    subsample: float = Field(..., gt=0.0, le=1.0)
    colsample_bytree: float = Field(..., gt=0.0, le=1.0)
    random_state: int = Field(..., ge=0)


class ForecastConfig(BaseModel):
    """Probabilistic quantile and conformal calibration configuration."""

    model_config = ConfigDict(extra="forbid")

    quantiles: list[float] = Field(..., min_length=3)
    conformal_alpha: float = Field(..., gt=0.0, lt=1.0)
    lgbm_params: LGBMParams
    quick_n_estimators: int = Field(..., ge=1)

    @field_validator("quantiles")
    @classmethod
    def validate_quantiles(cls, value: list[float]) -> list[float]:
        if any(not (0.0 < q < 1.0) for q in value):
            raise ValueError("All quantiles must lie strictly between 0 and 1.")
        if value != sorted(value) or len(set(value)) != len(value):
            raise ValueError("Quantiles must be strictly increasing and unique.")
        return value


class OptimizerConfig(BaseModel):
    """MILP, Stochastic MPC, CVaR, and heuristic optimization parameters."""

    model_config = ConfigDict(extra="forbid")

    horizon_ptus: int = Field(..., ge=1)
    solver: str = Field(..., min_length=1)
    n_scenarios: int = Field(..., ge=1)
    cvar_alpha: float = Field(..., gt=0.0, lt=1.0)
    cvar_weight_lambda: float = Field(..., ge=0.0, le=1.0)
    max_imbalance_fraction: float = Field(..., ge=0.0, le=1.0)
    heuristic_charge_ptus: int = Field(..., ge=1)
    heuristic_discharge_ptus: int = Field(..., ge=1)

    @model_validator(mode="after")
    def validate_heuristic_ptus(self) -> OptimizerConfig:
        if (
            self.heuristic_charge_ptus + self.heuristic_discharge_ptus
            > self.horizon_ptus
        ):
            raise ValueError(
                "Sum of heuristic_charge_ptus and heuristic_discharge_ptus "
                "cannot exceed horizon_ptus."
            )
        return self


class AppConfig(BaseModel):
    """Top-level validated application configuration."""

    model_config = ConfigDict(extra="forbid")

    battery: BatteryConfig
    data: DataConfig
    forecast: ForecastConfig
    optimizer: OptimizerConfig


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in YAML file: {path}")
    return data


def load_all_configs(config_dir: str | Path = "configs") -> AppConfig:
    """Load and validate all YAML configuration files from `config_dir`."""
    base = Path(config_dir)
    return AppConfig(
        battery=BatteryConfig(**_load_yaml(base / "battery_params.yaml")),
        data=DataConfig(**_load_yaml(base / "data_config.yaml")),
        forecast=ForecastConfig(**_load_yaml(base / "forecast_models.yaml")),
        optimizer=OptimizerConfig(**_load_yaml(base / "optimizer_config.yaml")),
    )
