"""TenneT single- and dual-pricing PTU settlement and PnL accounting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PTUSettlement:
    """Realized financial and physical settlement breakdown for one 15-min PTU."""

    da_revenue_eur: float
    imbalance_revenue_eur: float
    degradation_cost_eur: float
    net_pnl_eur: float
    imbalance_mwh: float
    p_phys_mw: float
    delta_p_mw: float


def compute_ptu_settlement(
    p_da: float,
    p_chg: float,
    p_dis: float,
    price_da: float,
    price_surplus: float,
    price_shortage: float,
    deg_cost: float,
    dt: float = 0.25,
) -> PTUSettlement:
    """Compute exact TenneT PTU PnL under strict Dutch market sign conventions.

    Sign convention:
    - `p_da` in `[-P_max, +P_max]`: positive = sell/export, negative = buy/charge.
    - `p_phys = p_dis - p_chg`: actual physical net export (MW).
    - `delta_p = p_phys - p_da`:
      * `delta_p > 0` (LONG / excess export): receives `price_surplus`.
      * `delta_p < 0` (SHORT / under-export): pays `price_shortage`.
    """
    p_phys = float(p_dis) - float(p_chg)
    delta_p = p_phys - float(p_da)

    da_rev = float(price_da) * float(p_da) * float(dt)
    long_mw = max(delta_p, 0.0)
    short_mw = max(-delta_p, 0.0)
    imb_rev = (
        float(price_surplus) * long_mw - float(price_shortage) * short_mw
    ) * float(dt)
    deg_eur = float(deg_cost) * (float(p_dis) + float(p_chg)) * float(dt)
    net_pnl = da_rev + imb_rev - deg_eur

    return PTUSettlement(
        da_revenue_eur=da_rev,
        imbalance_revenue_eur=imb_rev,
        degradation_cost_eur=deg_eur,
        net_pnl_eur=net_pnl,
        imbalance_mwh=delta_p * float(dt),
        p_phys_mw=p_phys,
        delta_p_mw=delta_p,
    )


def compute_series_settlement(
    p_da: np.ndarray,
    p_chg: np.ndarray,
    p_dis: np.ndarray,
    price_da: np.ndarray,
    price_surplus: np.ndarray,
    price_shortage: np.ndarray,
    deg_cost: float,
    dt: float = 0.25,
) -> dict[str, np.ndarray]:
    """Vectorized TenneT PTU settlement across an array of PTUs."""
    p_da_arr = np.asarray(p_da, dtype=np.float64)
    p_chg_arr = np.asarray(p_chg, dtype=np.float64)
    p_dis_arr = np.asarray(p_dis, dtype=np.float64)
    da_p = np.asarray(price_da, dtype=np.float64)
    surp_p = np.asarray(price_surplus, dtype=np.float64)
    short_p = np.asarray(price_shortage, dtype=np.float64)

    p_phys = p_dis_arr - p_chg_arr
    delta_p = p_phys - p_da_arr
    da_rev = da_p * p_da_arr * dt
    imb_rev = (
        surp_p * np.maximum(delta_p, 0.0) - short_p * np.maximum(-delta_p, 0.0)
    ) * dt
    deg_eur = deg_cost * (p_dis_arr + p_chg_arr) * dt
    net_pnl = da_rev + imb_rev - deg_eur

    return {
        "da_revenue_eur": da_rev,
        "imbalance_revenue_eur": imb_rev,
        "degradation_cost_eur": deg_eur,
        "net_pnl_eur": net_pnl,
        "imbalance_mwh": delta_p * dt,
        "p_phys_mw": p_phys,
        "delta_p_mw": delta_p,
    }
