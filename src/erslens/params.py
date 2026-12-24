from dataclasses import dataclass, replace
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CarParams:
    mass_kg: float = 768.0
    fuel_kg: float = 70.0
    fuel_per_lap_kg: float = 1.3
    cda_straight: float = 0.95
    cda_corner: float = 1.35
    crr: float = 0.012
    rho: float = 1.20
    ice_power_w: float = 400e3
    mguk_power_w: float = 350e3
    # C5.2.8 i of the FIA 2026 regulations, Section C Issue 21: available MGU-K power is
    # a1 - b1*v below the knee speed and a2 - b2*v above it, capped at mguk_power_w.
    taper_a1_w: float = 1.8e6
    taper_b1_w_per_kmh: float = 5e3
    taper_knee_kmh: float = 340.0
    taper_a2_w: float = 6.9e6
    taper_b2_w_per_kmh: float = 2e4
    # Ramp of the straight-line fits only (straightfit.py). The FIA's limit itself is power_fall_w_per_s below.
    mguk_ramp_w_per_s: float = 5e4
    es_capacity_j: float = 4.0e6
    harvest_per_lap_j: float = 8.5e6
    # Limits the FIA set per event in 2026; the defaults impose nothing beyond the MGU-K cap.
    superclip_max_w: float = 1e12   # harvesting while accelerating at full throttle
    deploy_max_w: float = 1e12      # MGU-K deployment outside designated zones
    eta_harvest: float = 0.90
    eta_deploy: float = 0.95
    traction_max_n: float = 14000.0
    brake_g_low: float = 1.8
    brake_g_high: float = 5.0
    brake_v_ref_ms: float = 83.0
    # Braking harvest at most what the command asks (brake-by-wire), so a harvest price can steer
    # it too; set only for the DP, whose recharge limit relies on that (research log, 2026-11-03).
    regen_by_command: bool = False
    # The speed taper (C5.2.8) limits only power used to propel the car; harvesting is limited by the
    # absolute MGU-K power (C5.2.7). True restores the model before 2026-11-04, which tapered both.
    harvest_taper: bool = False
    # Lift-and-coast commands in the DP's grid (research log, 2026-11-14); off reproduces earlier runs.
    lift_coast: bool = False
    # How fast ERS-K electrical power may fall at full throttle, W per s (C5.12.6-C5.12.7: 50 or 100 kW/s
    # by circuit). Infinite, as in every run before 2026-12-23, ignores the rule.
    power_fall_w_per_s: float = float("inf")
    # Most the MGU-K may harvest at the wheels; None uses mguk_power_w, as in every run before 2026-12-23.
    harvest_max_w: float | None = None
    # The engine may drive the MGU-K while the car slows at the corner limit, as Formula 1's own guide to the 2026 cars
    # describes (harvesting on part throttle). False, as in every run before 2026-12-25, leaves only braking power there.
    engine_charges_in_corners: bool = False

    @property
    def harvest_cap_w(self) -> float:
        return self.mguk_power_w if self.harvest_max_w is None else self.harvest_max_w

    def with_(self, **changes) -> "CarParams":
        return replace(self, **changes)


def electrical_limits(car: CarParams) -> CarParams:
    """The same car with the FIA's power limits taken as electrical (DC) power, as C5.2.7 and C5.2.8 state them.

    The model works in power at the wheels, so deployment limits shrink by the deployment efficiency and
    harvesting limits grow by the harvesting efficiency."""
    d, h = car.eta_deploy, car.eta_harvest
    return car.with_(mguk_power_w=car.mguk_power_w * d, taper_a1_w=car.taper_a1_w * d, taper_b1_w_per_kmh=car.taper_b1_w_per_kmh * d,
                     taper_a2_w=car.taper_a2_w * d, taper_b2_w_per_kmh=car.taper_b2_w_per_kmh * d, deploy_max_w=car.deploy_max_w * d,
                     harvest_max_w=car.harvest_cap_w / h, superclip_max_w=car.superclip_max_w / h)


def load_car_params(path: str | Path) -> CarParams:
    with open(path) as f:
        return CarParams(**yaml.safe_load(f)["car"])
