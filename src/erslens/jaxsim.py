"""Differentiable lap simulator in JAX, mirroring simulate.simulate for open-loop commands.

The energy strategy is an array of commands per track point, so it can be fitted or
learned by gradient descent, and car parameters are differentiable inputs.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .params import CarParams
from .physics import G, mguk_cap_kmh, braking_envelope
from .track import Track

jax.config.update("jax_enable_x64", True)

V_MIN = 5.0
# Commands at or below COAST_BASE mean lift-and-coast harvesting COAST_BASE - cmd watts; every other
# command keeps its meaning (deploy if positive, harvest at full throttle if negative).
COAST_BASE = -1e9
DIFF_PARAMS = ("cda_straight", "cda_corner", "ice_power_w", "eta_harvest", "eta_deploy")


@dataclass(frozen=True)
class StaticTrack:
    ds: float
    env: jnp.ndarray          # braking envelope at the next point, m/s
    straight: jnp.ndarray     # bool per point
    deploy_cap: jnp.ndarray   # W per point (FIA sector limit), inf where none


def static_track(track: Track, car: CarParams) -> StaticTrack:
    env = braking_envelope(track, car)
    cap = np.full(track.n, np.inf) if track.deploy_cap_w is None else np.asarray(track.deploy_cap_w, float)
    return StaticTrack(track.ds, jnp.asarray(np.roll(env, -1)), jnp.asarray(track.straight_mode), jnp.asarray(cap))


def params_of(car: CarParams) -> dict:
    return {k: jnp.asarray(getattr(car, k), dtype=jnp.float64) for k in DIFF_PARAMS}


def _mguk_cap(v, car: CarParams):
    return mguk_cap_kmh(v * 3.6, car, jnp)


def _step(p: dict, car: CarParams, ds: float, mass, carry, x, hard_soc: bool = True):
    """hard_soc=False removes the battery-window limits so gradients survive an empty or full
    battery; only optimizers use it, and they must penalize leaving the window themselves."""
    v, soc, harvested = carry
    cmd, target, straight = x[:3]
    coast = cmd <= COAST_BASE
    cmd = jnp.where(coast, cmd - COAST_BASE, cmd)  # off the envelope it acts as a harvest command
    deploy_cap = x[3] if len(x) > 3 else jnp.inf
    cda = jnp.where(straight, p["cda_straight"], p["cda_corner"])
    v_eff = jnp.maximum(v, V_MIN)
    resist = 0.5 * car.rho * cda * v_eff ** 2 + car.crr * mass * G
    cap_k = _mguk_cap(v_eff, car)
    cap_h = cap_k if car.harvest_taper else car.harvest_cap_w
    budget = jnp.maximum(0.0, car.harvest_per_lap_j - harvested)
    space = car.es_capacity_j - soc if hard_soc else jnp.inf
    dt_guess = ds / v_eff
    eh, ed = p["eta_harvest"], p["eta_deploy"]

    deploy = jnp.minimum(jnp.minimum(jnp.maximum(cmd, 0.0), cap_k), jnp.minimum(car.deploy_max_w, deploy_cap))
    if hard_soc:
        deploy = jnp.minimum(deploy, soc * ed / dt_guess)
    ice_h = jnp.where(cmd < 0.0,
                      jnp.minimum(jnp.minimum(jnp.minimum(-cmd, cap_h), p["ice_power_w"]),
                                  jnp.minimum(budget, space) / (eh * dt_guess)),
                      0.0)
    p_wheel = p["ice_power_w"] + deploy - ice_h
    f_drive = jnp.minimum(p_wheel / v_eff, car.traction_max_n)
    a = (f_drive - resist) / mass
    v_acc = jnp.sqrt(jnp.maximum(v * v + 2.0 * a * ds, V_MIN ** 2))

    # Lift-and-coast: no engine or deployment, active aero closed, the MGU-K harvesting.
    lift_h = jnp.minimum(jnp.minimum(-cmd, cap_h), jnp.minimum(budget, space) / (eh * dt_guess))
    resist_c = 0.5 * car.rho * p["cda_corner"] * v_eff ** 2 + car.crr * mass * G
    v_coast = jnp.sqrt(jnp.maximum(v * v - 2.0 * (lift_h / v_eff + resist_c) / mass * ds, V_MIN ** 2))
    lifting = coast & (v_coast <= target)
    lift_h = jnp.where(lifting, lift_h, 0.0)

    accel = (~lifting) & (v_acc <= target)
    f_needed = mass * (target ** 2 - v ** 2) / (2.0 * ds) + resist
    partial = (~accel) & (~lifting) & (f_needed >= 0.0)
    braking = (~accel) & (~lifting) & (f_needed < 0.0)
    v_next = jnp.where(accel, v_acc, jnp.where(lifting, v_coast, target))
    p_need = f_needed * v_eff
    deploy = jnp.where(accel, deploy, 0.0)
    ice_h = jnp.where(accel, jnp.minimum(ice_h, car.superclip_max_w),
                      jnp.where(partial, jnp.minimum(ice_h, jnp.maximum(0.0, p["ice_power_w"] - p_need)), 0.0))
    corner_ice = p["ice_power_w"] if car.engine_charges_in_corners else 0.0
    brake_h = jnp.where(braking,
                        jnp.minimum(jnp.minimum(corner_ice - p_need, cap_h),
                                    jnp.minimum(budget, space) / (eh * dt_guess)),
                        0.0)
    if car.regen_by_command:
        brake_h = jnp.minimum(brake_h, jnp.maximum(-cmd, 0.0))

    dt = 2.0 * ds / (v + v_next)
    e_in = eh * (ice_h + brake_h + lift_h) * dt
    soc_next = soc + e_in - deploy / ed * dt
    if hard_soc:
        soc_next = jnp.clip(soc_next, 0.0, car.es_capacity_j)
    superclip = jnp.where(accel, ice_h, 0.0)
    out = (v, soc, deploy, ice_h + brake_h + lift_h, dt, superclip, lift_h)
    return (v_next, soc_next, harvested + e_in), out


def simulate_laps(p: dict, cmd: jnp.ndarray, st: StaticTrack, car: CarParams, n_laps: int,
                  soc0_frac: float = 0.5, v0: float | None = None, hard_soc: bool = True):
    """Returns per-lap outputs stacked as (n_laps, n_points): v, soc, deploy, harvest, dt, and
    superclip, the part of harvest taken while accelerating at full throttle, and coast, the part
    taken while lifting and coasting."""
    v0 = jnp.minimum(st.env[-1], 80.0) if v0 is None else v0

    def lap(carry, lap_idx):
        v, soc = carry
        mass = car.mass_kg + jnp.maximum(0.0, car.fuel_kg - car.fuel_per_lap_kg * lap_idx)
        step = lambda c, x: _step(p, car, st.ds, mass, c, x, hard_soc)
        (v, soc, _), out = jax.lax.scan(step, (v, soc, 0.0), (cmd, st.env, st.straight, st.deploy_cap))
        return (v, soc), out

    _, outs = jax.lax.scan(lap, (jnp.asarray(v0, jnp.float64), soc0_frac * car.es_capacity_j),
                           jnp.arange(n_laps, dtype=jnp.float64))
    v, soc, deploy, harvest, dt, superclip, coast = outs
    return {"v": v, "soc": soc, "deploy": deploy, "harvest": harvest, "dt": dt, "superclip": superclip,
            "coast": coast}


def lap_times(out: dict) -> jnp.ndarray:
    return out["dt"].sum(axis=-1)
