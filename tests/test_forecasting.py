"""Unit tests for probabilistic DA forecasting, CQR calibration, and imbalance models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.data.feature_pipeline import build_feature_dataset, split_chronological
from src.data.synthetic_market import generate_synthetic_market_data
from src.forecasting.conformal import SplitConformalQuantileCalibrator
from src.forecasting.da_price_model import DayAheadQuantileForecaster
from src.forecasting.imbalance_model import ImbalanceRegimeForecaster
from src.utils.config_parser import AppConfig


@pytest.fixture(scope="module")
def synthetic_split():
    """Generate a compact synthetic chronological split for fast forecasting tests."""
    # 7 warmup + 25 train + 8 val + 8 test = 48 days
    raw = generate_synthetic_market_data(n_days=48, seed=42)
    feats = build_feature_dataset(raw, drop_warmup=True)
    return split_chronological(feats, train_days=25, val_days=8, test_days=8)


def test_split_conformal_calibrator_finite_sample_coverage() -> None:
    """Split CQR calibrator widens under-covered intervals to reach target coverage."""
    rng = np.random.default_rng(42)
    y_val = rng.normal(100.0, 20.0, size=1000)
    q_lo_val = np.full_like(y_val, 95.0)
    q_hi_val = np.full_like(y_val, 105.0)

    cal = SplitConformalQuantileCalibrator(alpha=0.10).fit(y_val, q_lo_val, q_hi_val)
    assert cal.q_hat_ is not None and cal.q_hat_ > 0.0

    y_test = rng.normal(100.0, 20.0, size=1000)
    lo, hi = cal.predict_intervals(
        np.full_like(y_test, 95.0),
        np.full_like(y_test, 105.0),
    )
    cov = cal.empirical_coverage(y_test, lo, hi)
    assert 0.84 <= cov <= 0.96


def test_day_ahead_forecaster_quantiles_coverage_and_persistence(
    app_config: AppConfig,
    synthetic_split,
    tmp_path: Path,
) -> None:
    """DA forecaster enforces non-crossing quantiles, valid CQR coverage, and save/load."""
    model = DayAheadQuantileForecaster(config=app_config.forecast, quick=True)
    model.fit(synthetic_split.train, synthetic_split.val)
    preds = model.predict(synthetic_split.test)

    assert np.all(preds["q10"] <= preds["q50"] + 1e-12)
    assert np.all(preds["q50"] <= preds["q90"] + 1e-12)
    assert np.all(preds["q10_cal"] <= preds["q50"] + 1e-12)
    assert np.all(preds["q50"] <= preds["q90_cal"] + 1e-12)

    y_test = synthetic_split.test["price_da"].to_numpy()
    cov = SplitConformalQuantileCalibrator.empirical_coverage(
        y_test, preds["q10_cal"], preds["q90_cal"]
    )
    assert 0.75 <= cov <= 1.00

    ckpt = model.save(tmp_path / "da_model.joblib")
    loaded = DayAheadQuantileForecaster.load(ckpt)
    loaded_preds = loaded.predict(synthetic_split.test)
    for key in ("q10", "q50", "q90", "q10_cal", "q90_cal"):
        assert np.allclose(preds[key], loaded_preds[key], atol=1e-12)


def test_imbalance_forecaster_probabilities_scenarios_and_persistence(
    app_config: AppConfig,
    synthetic_split,
    tmp_path: Path,
) -> None:
    """Imbalance forecaster outputs normalized probabilities and valid price scenarios."""
    da_model = DayAheadQuantileForecaster(config=app_config.forecast, quick=True)
    da_model.fit(synthetic_split.train, synthetic_split.val)
    da_preds = da_model.predict(synthetic_split.test)

    imb_model = ImbalanceRegimeForecaster(config=app_config.forecast, quick=True)
    imb_model.fit(synthetic_split.train)
    imb_preds = imb_model.predict(synthetic_split.test)

    probs = imb_preds["state_probs"]
    assert probs.shape == (synthetic_split.test.height, 4)
    assert np.all(probs >= 0.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(imb_preds["spread_q10"] <= imb_preds["spread_q50"] + 1e-12)
    assert np.all(imb_preds["spread_q50"] <= imb_preds["spread_q90"] + 1e-12)

    for n_scen in (1, 3, 5):
        scenarios = ImbalanceRegimeForecaster.generate_scenarios(
            da_preds=da_preds,
            imb_preds=imb_preds,
            n_scenarios=n_scen,
        )
        assert scenarios.probabilities.shape == (n_scen,)
        assert np.isclose(scenarios.probabilities.sum(), 1.0, atol=1e-9)
        assert scenarios.da_prices.shape == (n_scen, synthetic_split.test.height)
        assert np.all(scenarios.shortage_prices >= scenarios.surplus_prices - 1e-12)

    ckpt = imb_model.save(tmp_path / "imb_model.joblib")
    loaded = ImbalanceRegimeForecaster.load(ckpt)
    loaded_preds = loaded.predict(synthetic_split.test)
    assert np.allclose(
        imb_preds["state_probs"], loaded_preds["state_probs"], atol=1e-12
    )
    assert np.allclose(imb_preds["spread_q50"], loaded_preds["spread_q50"], atol=1e-12)


def test_imbalance_forecaster_handles_missing_classes_safely(
    app_config: AppConfig,
    synthetic_split,
) -> None:
    """Classifier handles training slices missing one or more regulation states."""
    # Filter out state 2 and state 0 to leave only states {-1, 1}
    two_class_train = synthetic_split.train.filter(
        pl.col("regulation_state").is_in([-1, 1])
    )
    model_two = ImbalanceRegimeForecaster(config=app_config.forecast, quick=True)
    model_two.fit(two_class_train)
    preds_two = model_two.predict(synthetic_split.test.head(32))
    assert preds_two["state_probs"].shape == (32, 4)
    assert np.allclose(preds_two["state_probs"].sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(preds_two["state_probs"][:, 1], 0.0)  # state 0 unseen
    assert np.allclose(preds_two["state_probs"][:, 3], 0.0)  # state 2 unseen

    # Single-class edge case
    one_class_train = synthetic_split.train.filter(pl.col("regulation_state") == 1)
    model_one = ImbalanceRegimeForecaster(config=app_config.forecast, quick=True)
    model_one.fit(one_class_train)
    preds_one = model_one.predict(synthetic_split.test.head(16))
    assert np.allclose(preds_one["state_probs"][:, 2], 1.0)
    assert np.allclose(preds_one["state_probs"].sum(axis=1), 1.0, atol=1e-6)
