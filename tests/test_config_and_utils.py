"""Unit tests for configuration schemas, YAML loading, logging, and seeding."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.utils.config_parser import (
    AppConfig,
    BatteryConfig,
    ForecastConfig,
    LGBMParams,
    OptimizerConfig,
    load_all_configs,
)
from src.utils.logger import get_logger, set_global_seed


def test_load_all_configs_succeeds(app_config: AppConfig) -> None:
    """Verify all default YAML configs load and validate with expected values."""
    assert app_config.battery.power_mw == pytest.approx(10.0)
    assert app_config.battery.capacity_mwh == pytest.approx(20.0)
    assert app_config.battery.usable_capacity_mwh == pytest.approx(16.0)
    assert app_config.battery.soc_min_mwh == pytest.approx(2.0)
    assert app_config.battery.soc_max_mwh == pytest.approx(18.0)
    assert app_config.battery.soc_init_mwh == pytest.approx(10.0)
    assert app_config.data.bidding_zone == "NL"
    assert app_config.data.gate_closure_hour_cet == 12
    assert app_config.forecast.quantiles == [0.10, 0.50, 0.90]
    assert app_config.optimizer.solver == "HIGHS"
    assert app_config.optimizer.horizon_ptus == 96


def test_load_all_configs_missing_directory_raises(tmp_path: Path) -> None:
    """Loading from a directory without config YAMLs raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_all_configs(tmp_path / "nonexistent")


def test_battery_config_rejects_invalid_soc_bounds() -> None:
    """soc_min_frac >= soc_max_frac must be rejected by Pydantic validation."""
    with pytest.raises(ValidationError):
        BatteryConfig(
            power_mw=10.0,
            capacity_mwh=20.0,
            dt_hours=0.25,
            soc_min_frac=0.90,
            soc_max_frac=0.90,
            soc_init_frac=0.90,
            eta_charge=0.94,
            eta_discharge=0.94,
            degradation_cost_eur_per_mwh=12.0,
            max_daily_cycles=2.0,
        )


def test_battery_config_rejects_out_of_range_soc_init() -> None:
    """soc_init_frac outside [soc_min_frac, soc_max_frac] must be rejected."""
    with pytest.raises(ValidationError):
        BatteryConfig(
            power_mw=10.0,
            capacity_mwh=20.0,
            dt_hours=0.25,
            soc_min_frac=0.10,
            soc_max_frac=0.90,
            soc_init_frac=0.05,
            eta_charge=0.94,
            eta_discharge=0.94,
            degradation_cost_eur_per_mwh=12.0,
            max_daily_cycles=2.0,
        )


def test_battery_config_rejects_invalid_efficiency() -> None:
    """Efficiency outside (0, 1] must be rejected."""
    with pytest.raises(ValidationError):
        BatteryConfig(
            power_mw=10.0,
            capacity_mwh=20.0,
            dt_hours=0.25,
            soc_min_frac=0.10,
            soc_max_frac=0.90,
            soc_init_frac=0.50,
            eta_charge=1.05,
            eta_discharge=0.94,
            degradation_cost_eur_per_mwh=12.0,
            max_daily_cycles=2.0,
        )


def test_forecast_config_rejects_unsorted_quantiles() -> None:
    """Quantiles must be strictly increasing within (0, 1)."""
    with pytest.raises(ValidationError):
        ForecastConfig(
            quantiles=[0.50, 0.10, 0.90],
            conformal_alpha=0.10,
            lgbm_params=LGBMParams(
                n_estimators=50,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
            ),
            quick_n_estimators=20,
        )


def test_optimizer_config_rejects_excessive_heuristic_ptus() -> None:
    """Heuristic charge + discharge PTUs cannot exceed horizon_ptus."""
    with pytest.raises(ValidationError):
        OptimizerConfig(
            horizon_ptus=12,
            solver="HIGHS",
            n_scenarios=5,
            cvar_alpha=0.90,
            cvar_weight_lambda=0.25,
            max_imbalance_fraction=0.50,
            heuristic_charge_ptus=8,
            heuristic_discharge_ptus=8,
        )


def test_global_seed_determinism() -> None:
    """Repeated calls to set_global_seed produce identical random sequences."""
    set_global_seed(123)
    py_first = [random.random() for _ in range(5)]
    np_first = np.random.rand(5)

    set_global_seed(123)
    py_second = [random.random() for _ in range(5)]
    np_second = np.random.rand(5)

    assert py_first == py_second
    assert np.array_equal(np_first, np_second)


def test_global_seed_negative_raises() -> None:
    """Negative random seeds must raise ValueError."""
    with pytest.raises(ValueError):
        set_global_seed(-1)


def test_get_logger_no_duplicate_handlers() -> None:
    """Calling get_logger multiple times does not attach duplicate handlers."""
    logger_a = get_logger("nl_bess_coopt.test_logger", level=logging.DEBUG)
    logger_b = get_logger("nl_bess_coopt.test_logger", level=logging.DEBUG)
    assert logger_a is logger_b
    assert len(logger_a.handlers) == 1
