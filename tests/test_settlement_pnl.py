"""Hand-calculated unit tests for TenneT single/dual-pricing PTU settlement PnL."""

from __future__ import annotations

import numpy as np
import pytest

from src.backtest.settlement import compute_ptu_settlement, compute_series_settlement


def test_pure_da_discharge_and_charge_zero_imbalance() -> None:
    """Verify exact PnL for pure Day-Ahead discharge and charge with zero deviation."""
    # Pure DA discharge: P_DA = +10 MW, P_dis = 10 MW, P_chg = 0, price_da = 120 EUR/MWh
    # DA rev = 120 * 10 * 0.25 = 300.0 EUR; Deg = 12 * 10 * 0.25 = 30.0 EUR; Net = 270.0 EUR
    dis = compute_ptu_settlement(
        p_da=10.0,
        p_chg=0.0,
        p_dis=10.0,
        price_da=120.0,
        price_surplus=100.0,
        price_shortage=150.0,
        deg_cost=12.0,
        dt=0.25,
    )
    assert dis.da_revenue_eur == pytest.approx(300.0)
    assert dis.imbalance_revenue_eur == pytest.approx(0.0)
    assert dis.degradation_cost_eur == pytest.approx(30.0)
    assert dis.net_pnl_eur == pytest.approx(270.0)
    assert dis.imbalance_mwh == pytest.approx(0.0)

    # Pure DA charge: P_DA = -8 MW, P_chg = 8 MW, P_dis = 0, price_da = 40 EUR/MWh
    # DA rev = 40 * (-8) * 0.25 = -80.0 EUR; Deg = 12 * 8 * 0.25 = 24.0 EUR; Net = -104.0 EUR
    chg = compute_ptu_settlement(
        p_da=-8.0,
        p_chg=8.0,
        p_dis=0.0,
        price_da=40.0,
        price_surplus=30.0,
        price_shortage=50.0,
        deg_cost=12.0,
        dt=0.25,
    )
    assert chg.da_revenue_eur == pytest.approx(-80.0)
    assert chg.imbalance_revenue_eur == pytest.approx(0.0)
    assert chg.degradation_cost_eur == pytest.approx(24.0)
    assert chg.net_pnl_eur == pytest.approx(-104.0)


def test_single_pricing_states_long_and_short_deviations() -> None:
    """States -1/+1 apply single pricing (price_shortage == price_surplus)."""
    # State +1 (shortage): single price = 300 EUR/MWh, DA = 100 EUR/MWh
    # Nominate P_DA = +4 MW, physically discharge P_dis = +10 MW -> Delta_P = +6 MW (LONG)
    # DA rev = 100 * 4 * 0.25 = 100.0; Imb rev = 300 * 6 * 0.25 = 450.0
    # Deg = 12 * 10 * 0.25 = 30.0; Net = 520.0 EUR
    long_pos = compute_ptu_settlement(
        p_da=4.0,
        p_chg=0.0,
        p_dis=10.0,
        price_da=100.0,
        price_surplus=300.0,
        price_shortage=300.0,
        deg_cost=12.0,
        dt=0.25,
    )
    assert long_pos.delta_p_mw == pytest.approx(6.0)
    assert long_pos.imbalance_revenue_eur == pytest.approx(450.0)
    assert long_pos.net_pnl_eur == pytest.approx(520.0)

    # State -1 (surplus): single price = -40 EUR/MWh, DA = 60 EUR/MWh
    # Nominate P_DA = 0 MW, physically charge P_chg = 6 MW -> Delta_P = -6 MW (SHORT)
    # Short pays price_shortage = -40 EUR/MWh -> receives +40 * 6 * 0.25 = +60.0 EUR!
    # Deg = 12 * 6 * 0.25 = 18.0; Net = 42.0 EUR
    short_neg = compute_ptu_settlement(
        p_da=0.0,
        p_chg=6.0,
        p_dis=0.0,
        price_da=60.0,
        price_surplus=-40.0,
        price_shortage=-40.0,
        deg_cost=12.0,
        dt=0.25,
    )
    assert short_neg.delta_p_mw == pytest.approx(-6.0)
    assert short_neg.imbalance_revenue_eur == pytest.approx(60.0)
    assert short_neg.net_pnl_eur == pytest.approx(42.0)


def test_dual_pricing_state_2_penalizes_both_long_and_short() -> None:
    """State 2 dual pricing: long receives low surplus price, short pays high shortage price."""
    da_p = 100.0
    surp_p = 40.0
    short_p = 220.0

    # Zero deviation baseline: P_DA = +4 MW, P_dis = +4 MW -> DA rev = 100, deg = 12, Net = 88
    zero_dev = compute_ptu_settlement(
        p_da=4.0,
        p_chg=0.0,
        p_dis=4.0,
        price_da=da_p,
        price_surplus=surp_p,
        price_shortage=short_p,
        deg_cost=12.0,
        dt=0.25,
    )

    # Long deviation (+2 MW extra export): receives 40 EUR/MWh instead of 100 EUR/MWh
    # DA rev = 100 * 4 * 0.25 = 100; Imb rev = 40 * 2 * 0.25 = 20; Deg = 12 * 6 * 0.25 = 18
    long_dual = compute_ptu_settlement(
        p_da=4.0,
        p_chg=0.0,
        p_dis=6.0,
        price_da=da_p,
        price_surplus=surp_p,
        price_shortage=short_p,
        deg_cost=12.0,
        dt=0.25,
    )
    assert long_dual.imbalance_revenue_eur == pytest.approx(20.0)
    assert long_dual.net_pnl_eur == pytest.approx(102.0)
    # Compare vs nominating the full 6 MW on DA (which would earn 100*6*0.25 - 18 = 132)
    assert long_dual.net_pnl_eur < (da_p * 6.0 - 12.0 * 6.0) * 0.25

    # Short deviation (-2 MW under export): pays 220 EUR/MWh!
    # DA rev = 100 * 4 * 0.25 = 100; Imb rev = -220 * 2 * 0.25 = -110; Deg = 12 * 2 * 0.25 = 6
    short_dual = compute_ptu_settlement(
        p_da=4.0,
        p_chg=0.0,
        p_dis=2.0,
        price_da=da_p,
        price_surplus=surp_p,
        price_shortage=short_p,
        deg_cost=12.0,
        dt=0.25,
    )
    assert short_dual.imbalance_revenue_eur == pytest.approx(-110.0)
    assert short_dual.net_pnl_eur == pytest.approx(-16.0)
    assert short_dual.net_pnl_eur < zero_dev.net_pnl_eur


def test_negative_da_prices_pay_to_charge_penalize_discharge() -> None:
    """Negative prices reward charging and penalize discharging."""
    # Charge 10 MW at -80 EUR/MWh: DA rev = (-80) * (-10) * 0.25 = +200.0; Deg = 30.0; Net = +170.0
    chg = compute_ptu_settlement(
        p_da=-10.0,
        p_chg=10.0,
        p_dis=0.0,
        price_da=-80.0,
        price_surplus=-80.0,
        price_shortage=-80.0,
        deg_cost=12.0,
        dt=0.25,
    )
    assert chg.da_revenue_eur == pytest.approx(200.0)
    assert chg.net_pnl_eur == pytest.approx(170.0)

    # Discharge 10 MW at -80 EUR/MWh: DA rev = -200.0; Deg = 30.0; Net = -230.0
    dis = compute_ptu_settlement(
        p_da=10.0,
        p_chg=0.0,
        p_dis=10.0,
        price_da=-80.0,
        price_surplus=-80.0,
        price_shortage=-80.0,
        deg_cost=12.0,
        dt=0.25,
    )
    assert dis.da_revenue_eur == pytest.approx(-200.0)
    assert dis.net_pnl_eur == pytest.approx(-230.0)


def test_vectorized_settlement_matches_scalar() -> None:
    """compute_series_settlement matches compute_ptu_settlement for every PTU."""
    p_da = np.array([10.0, -6.0, 4.0, 0.0])
    p_chg = np.array([0.0, 6.0, 0.0, 5.0])
    p_dis = np.array([10.0, 0.0, 2.0, 0.0])
    da_p = np.array([120.0, -50.0, 100.0, 60.0])
    surp_p = np.array([120.0, -50.0, 40.0, -20.0])
    short_p = np.array([120.0, -50.0, 210.0, -20.0])

    vec = compute_series_settlement(
        p_da, p_chg, p_dis, da_p, surp_p, short_p, deg_cost=12.0, dt=0.25
    )
    for i in range(4):
        scalar = compute_ptu_settlement(
            p_da[i], p_chg[i], p_dis[i], da_p[i], surp_p[i], short_p[i], 12.0, 0.25
        )
        assert vec["net_pnl_eur"][i] == pytest.approx(scalar.net_pnl_eur)
        assert vec["da_revenue_eur"][i] == pytest.approx(scalar.da_revenue_eur)
        assert vec["imbalance_revenue_eur"][i] == pytest.approx(
            scalar.imbalance_revenue_eur
        )
