"""Physical BESS state-of-charge transition model with cycle and degradation tracking."""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.config_parser import BatteryConfig


@dataclass(frozen=True)
class BatteryState:
    """Immutable snapshot of BESS physical and cumulative accounting state."""

    soc_mwh: float
    daily_discharged_mwh: float = 0.0
    cumulative_throughput_mwh: float = 0.0
    cumulative_degradation_eur: float = 0.0
    step_count: int = 0


class BatteryPhysics:
    """Exact physical transition model enforcing power, SoC, and cycle limits."""

    def __init__(self, config: BatteryConfig) -> None:
        self.config = config

    def initial_state(self, soc_mwh: float | None = None) -> BatteryState:
        """Create an initial battery state within `[soc_min_mwh, soc_max_mwh]`."""
        soc = self.config.soc_init_mwh if soc_mwh is None else float(soc_mwh)
        if not (
            self.config.soc_min_mwh - 1e-9 <= soc <= self.config.soc_max_mwh + 1e-9
        ):
            raise ValueError(
                f"Initial SoC {soc:.4f} MWh outside allowed range "
                f"[{self.config.soc_min_mwh:.4f}, {self.config.soc_max_mwh:.4f}]."
            )
        soc = min(max(soc, self.config.soc_min_mwh), self.config.soc_max_mwh)
        return BatteryState(soc_mwh=soc)

    @staticmethod
    def reset_daily_counters(state: BatteryState) -> BatteryState:
        """Reset daily discharge counter at the boundary of a new delivery day."""
        return BatteryState(
            soc_mwh=state.soc_mwh,
            daily_discharged_mwh=0.0,
            cumulative_throughput_mwh=state.cumulative_throughput_mwh,
            cumulative_degradation_eur=state.cumulative_degradation_eur,
            step_count=state.step_count,
        )

    def remaining_daily_discharge_mwh(self, state: BatteryState) -> float:
        """Return remaining allowable discharge energy (MWh) for the current day."""
        max_mwh = self.config.max_daily_cycles * self.config.usable_capacity_mwh
        return max(0.0, max_mwh - state.daily_discharged_mwh)

    def max_feasible_charge_mw(self, state: BatteryState) -> float:
        """Maximum physically feasible charge power (MW) for one PTU."""
        headroom_mwh = max(0.0, self.config.soc_max_mwh - state.soc_mwh)
        energy_limited_mw = headroom_mwh / (
            self.config.eta_charge * self.config.dt_hours
        )
        return min(self.config.power_mw, energy_limited_mw)

    def max_feasible_discharge_mw(self, state: BatteryState) -> float:
        """Maximum physically and warranty-feasible discharge power (MW) for one PTU."""
        available_mwh = max(0.0, state.soc_mwh - self.config.soc_min_mwh)
        energy_limited_mw = (
            available_mwh * self.config.eta_discharge / self.config.dt_hours
        )
        cycle_limited_mw = (
            self.remaining_daily_discharge_mwh(state) / self.config.dt_hours
        )
        return min(self.config.power_mw, energy_limited_mw, cycle_limited_mw)

    def daily_cycles(self, state: BatteryState) -> float:
        """Return full-equivalent discharge cycles completed in the current day."""
        return state.daily_discharged_mwh / self.config.usable_capacity_mwh

    def step(
        self,
        state: BatteryState,
        p_chg_mw: float,
        p_dis_mw: float,
    ) -> tuple[BatteryState, float, float, float]:
        """Advance battery state by one PTU, enforcing all physical constraints.

        Returns
        -------
        tuple[BatteryState, float, float, float]
            `(next_state, realized_p_chg_mw, realized_p_dis_mw, degradation_eur)`
        """
        req_chg = max(0.0, float(p_chg_mw))
        req_dis = max(0.0, float(p_dis_mw))

        # Prevent simultaneous charging and discharging by netting into one direction
        if req_chg > 0.0 and req_dis > 0.0:
            if req_dis >= req_chg:
                req_dis -= req_chg
                req_chg = 0.0
            else:
                req_chg -= req_dis
                req_dis = 0.0

        actual_chg = min(req_chg, self.max_feasible_charge_mw(state))
        actual_dis = min(req_dis, self.max_feasible_discharge_mw(state))

        dt = self.config.dt_hours
        next_soc = (
            state.soc_mwh
            + (
                self.config.eta_charge * actual_chg
                - (1.0 / self.config.eta_discharge) * actual_dis
            )
            * dt
        )
        # Clamp numerical round-off strictly inside [E_min, E_max]
        next_soc = min(max(next_soc, self.config.soc_min_mwh), self.config.soc_max_mwh)

        throughput_mwh = (actual_chg + actual_dis) * dt
        degradation_eur = self.config.degradation_cost_eur_per_mwh * throughput_mwh

        next_state = BatteryState(
            soc_mwh=next_soc,
            daily_discharged_mwh=state.daily_discharged_mwh + actual_dis * dt,
            cumulative_throughput_mwh=state.cumulative_throughput_mwh + throughput_mwh,
            cumulative_degradation_eur=state.cumulative_degradation_eur
            + degradation_eur,
            step_count=state.step_count + 1,
        )
        return next_state, actual_chg, actual_dis, degradation_eur
