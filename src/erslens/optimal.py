"""Lap-time-optimal electric energy deployment by dynamic programming (method M1).

State: speed and battery state of charge at each track point. Decision: the electric power
command (positive deploys, negative harvests from the engine). Transitions use
jaxsim._step itself, so the optimizer and the simulator share one physics model, and every
optimal strategy can be replayed in the simulator to check the optimizer's own lap time.

The lap starts at the slowest point of the circuit, where speed is set by grip, so the lap is
steady-state in speed. Energy neutrality is a hard terminal constraint: the battery must end
the lap at least as charged as it started. The per-lap harvest limit is enforced with a
Lagrange multiplier found by bisection.
"""
import os
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

from .jaxsim import COAST_BASE, V_MIN, _step, params_of, simulate_laps, static_track
from .params import CarParams
from .track import Track
from .physics import braking_envelope

MISS_PENALTY_S_PER_J = 1e-3   # ending the lap 1 kJ short costs 1 s: never worth it


def dp_backend() -> str:
    """ERSLENS_DP_BACKEND: "xla" (default) or "cuda" (the hand-written kernel in cuda_dp, GPU only)."""
    backend = os.environ.get("ERSLENS_DP_BACKEND", "xla")
    if backend not in ("xla", "cuda"):
        raise ValueError(f"ERSLENS_DP_BACKEND must be xla or cuda, not {backend!r}")
    return backend


@dataclass(frozen=True)
class Grid:
    v_ms: np.ndarray
    soc_j: np.ndarray
    cmd_w: np.ndarray


def default_grid(car: CarParams, n_soc: int = 81) -> Grid:
    deploy = np.arange(0.0, car.mguk_power_w + 1.0, 25e3)
    if deploy[-1] < car.mguk_power_w - 1.0:
        deploy = np.append(deploy, car.mguk_power_w)
    harvest = np.array([75e3, 150e3, 250e3, car.harvest_cap_w])
    coast = COAST_BASE - harvest if car.lift_coast else np.array([])
    return Grid(np.arange(V_MIN, 101.0, 1.0), np.linspace(0.0, car.es_capacity_j, n_soc),
                np.concatenate([coast[::-1], -harvest[::-1], deploy]))


@dataclass
class Solution:
    track: Track
    car: CarParams
    cmd_w: np.ndarray
    soc0_j: float
    harvest_price_s_per_j: float
    lap_time_dp_s: float
    lap_time_sim_s: float
    out: dict
    dual_bound_s: float = float("-inf")

    @property
    def optimality_gap_s(self) -> float:
        """How much faster any lap within the recharge limit could be, on the DP's own model and grid.

        For any harvest price p the DP returns J(p) = min(T + p H); every lap with H <= budget B
        has T >= J(p) - p B (weak duality). The bound is the best such value over the prices tried.
        """
        return self.lap_time_dp_s - self.dual_bound_s

    @property
    def gap_or_nan(self) -> float:
        return self.optimality_gap_s if np.isfinite(self.dual_bound_s) else float("nan")

    @property
    def harvested_j(self) -> float:
        return float((self.out["harvest"] * self.out["dt"]).sum() * self.car.eta_harvest)

    @property
    def soc_end_j(self) -> float:
        o = self.out
        return float(o["soc"][-1] + (self.car.eta_harvest * o["harvest"][-1]
                                     - o["deploy"][-1] / self.car.eta_deploy) * o["dt"][-1])


def race_car(car: CarParams) -> CarParams:
    """Mid-race fuel load, constant over the lap."""
    return car.with_(fuel_kg=car.fuel_kg / 2.0, fuel_per_lap_kg=0.0)


def dp_car(car: CarParams) -> CarParams:
    """race_car with braking harvest chosen by the command, as the DP's recharge pricing needs."""
    return race_car(car).with_(regen_by_command=True)


def start_at_slowest_point(track: Track, car: CarParams) -> Track:
    k = int(np.argmin(braking_envelope(track, car)))
    roll = lambda a: None if a is None else np.roll(a, -k)
    return Track(track.name, track.distance_m, roll(track.v_limit_ms), roll(track.straight_mode),
                 roll(track.elevation_m), roll(track.deploy_cap_w))


def _transition(p, car, ds, mass, V, S, U, target, straight, deploy_cap=jnp.inf):
    """Every (speed, command, charge) at one track point, in that order: charge last puts
    neighbouring charges side by side, which read neighbouring value-table cells (1.4x faster on a
    T4 than command last, identical results; research log 2026-10-31)."""
    carry = (V[:, None, None], S[None, None, :], 0.0)
    (v_next, s_next, e_in), (_, _, _, _, dt, _, _) = _step(p, car, ds, mass, carry, (U[None, :, None], target, straight, deploy_cap))
    return v_next, s_next, e_in, dt


def _interp(value, grid: Grid, v, s):
    iv = (v - grid.v_ms[0]) / (grid.v_ms[1] - grid.v_ms[0])
    i_s = s / (grid.soc_j[1] - grid.soc_j[0])
    shape = v.shape
    return map_coordinates(value, [iv.ravel(), i_s.ravel()], order=1, mode="nearest").reshape(shape)


class _Compiled:
    """Backward DP, forward rollout and simulator replay, compiled once per circuit and car."""

    def __init__(self, track: Track, car: CarParams, grid: Grid, terminal: bool):
        unlimited = car.with_(harvest_per_lap_j=np.inf)
        st = static_track(track, car)
        p, mass = params_of(car), car.mass_kg + car.fuel_kg
        V, S, U = (jnp.asarray(a) for a in (grid.v_ms, grid.soc_j, grid.cmd_w))
        self.v0 = float(st.env[-1])

        def backward(soc0, price):
            short = jnp.maximum(0.0, soc0 - S)[None, :] * jnp.ones((len(V), 1))
            v_end = MISS_PENALTY_S_PER_J * short if terminal else jnp.zeros((len(V), len(S)))

            def back(value_next, x):
                target, straight, cap = x
                v_n, s_n, e_in, dt = _transition(p, unlimited, st.ds, mass, V, S, U, target, straight, cap)
                value = (dt + price * e_in + _interp(value_next, grid, v_n, s_n)).min(axis=1)
                return value, value

            _, values = jax.lax.scan(back, v_end, (st.env, st.straight, st.deploy_cap), reverse=True)
            return values, v_end

        def forward(values, v_end, soc0, price):
            nxt = jnp.concatenate([values[1:], v_end[None]], axis=0)

            def fwd(state, x):
                v, s = state
                target, straight, cap, value_next = x
                (v_n, s_n, e_in), (_, _, _, _, dt, _, _) = _step(p, unlimited, st.ds, mass, (v, s, 0.0),
                                                            (U, target, straight, cap))
                j = jnp.argmin(dt + price * e_in + _interp(value_next, grid, v_n, s_n))
                return (v_n[j], s_n[j]), U[j]

            _, cmd = jax.lax.scan(fwd, (jnp.asarray(self.v0), soc0), (st.env, st.straight, st.deploy_cap, nxt))
            start = _interp(values[0], grid, jnp.asarray([self.v0]), jnp.asarray([soc0]))[0]
            return cmd, start

        def replay(cmd, soc0):
            out = simulate_laps(p, cmd, st, car, 1, soc0 / car.es_capacity_j, self.v0)
            return {k: a[0] for k, a in out.items()}

        def planned_harvest(cmd, soc0):
            # With the recharge limit lifted: the replay under the limit stops harvesting once it is
            # reached, so it can never show that a plan wanted more (research log, 2026-11-03).
            out = simulate_laps(p, cmd, st, unlimited, 1, soc0 / car.es_capacity_j, self.v0)
            return (out["harvest"][0] * out["dt"][0]).sum() * car.eta_harvest

        self.backward, self.forward, self.replay = jax.jit(backward), jax.jit(forward), jax.jit(replay)
        self.planned_harvest = jax.jit(planned_harvest)
        if dp_backend() == "cuda":
            from .cuda_dp import CudaBackward, constants

            cuda = CudaBackward(grid.v_ms, grid.soc_j, grid.cmd_w, np.asarray(st.env), np.asarray(st.straight),
                                constants(p, unlimited, st.ds, mass), terminal, MISS_PENALTY_S_PER_J,
                                np.asarray(st.deploy_cap))

            def backward_cuda(soc0, price):
                values, v_end = cuda(float(soc0), float(price))
                return jax.dlpack.from_dlpack(values), jax.dlpack.from_dlpack(v_end)

            self.backward = backward_cuda


def compiled(track: Track, car: CarParams, grid: Grid, terminal: bool) -> _Compiled:
    if np.isfinite(car.power_fall_w_per_s):
        from .power_fall import CompiledLegal

        return CompiledLegal(track, car, grid, terminal)
    return _Compiled(track, car, grid, terminal)


def _attempt(c: _Compiled, car: CarParams, track: Track, soc0: float, price: float):
    values, v_end = c.backward(soc0, price)
    cmd, start_cost = c.forward(values, v_end, soc0, price)
    out = {k: np.asarray(a) for k, a in c.replay(cmd, soc0).items()}
    harvested = float((out["harvest"] * out["dt"]).sum() * car.eta_harvest)
    planned = float(c.planned_harvest(cmd, soc0))
    return Solution(track, car, np.asarray(cmd), soc0, price,
                    float(start_cost) - price * harvested, float(out["dt"].sum()), out), planned


def _priced(attempt, budget: float, lo: float, hi: float, n_bisect: int):
    """Smallest price in [lo, hi] whose strategy respects the harvest budget, by bisection."""
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        (lo, hi) = (mid, hi) if attempt(mid)[1] > budget else (lo, mid)
    return attempt(hi)[0]


class _Bounded:
    """Wraps an attempt function and keeps the best dual bound J(p) - p B over every price it is called with."""

    def __init__(self, attempt, budget: float):
        self.attempt, self.budget, self.bound = attempt, budget, float("-inf")

    def __call__(self, price):
        sol, planned = self.attempt(price)
        start_cost = sol.lap_time_dp_s + price * sol.harvested_j
        self.bound = max(self.bound, start_cost - price * self.budget)
        return sol, planned

    def stamp(self, sol: Solution) -> Solution:
        sol.dual_bound_s = self.bound
        return sol


def solve(track: Track, car: CarParams, grid: Grid | None = None, soc0_fracs=(0.25, 0.5, 0.75),
          terminal: bool = True, max_bisect: int = 12) -> Solution:
    """Optimal one-lap strategy for a mid-race car, with the harvest limit enforced.

    lap_time_dp_s is the DP's own prediction of the lap time (its optimal cost minus the harvest
    price term), to be compared with lap_time_sim_s from replaying the strategy in the simulator;
    the two agree once the grid is fine enough, which is the convergence check.
    """
    car = dp_car(car)
    track = start_at_slowest_point(track, car)
    grid = grid or default_grid(car)
    c = compiled(track, car, grid, terminal)
    budget = car.harvest_per_lap_j

    best = None
    for frac in soc0_fracs:
        attempt = _Bounded(lambda price, soc0=frac * car.es_capacity_j: _attempt(c, car, track, soc0, price), budget)
        sol, harvested = attempt(0.0)
        if harvested > budget:
            hi = 1e-6
            while attempt(hi)[1] > budget:
                hi *= 4.0
            sol = _priced(attempt, budget, 0.0, hi, max_bisect)
        sol = attempt.stamp(sol)
        if best is None or sol.lap_time_sim_s < best.lap_time_sim_s:
            best = sol
    return best


def grid_with(car: CarParams, dv: float, n_soc: int) -> Grid:
    return Grid(np.arange(V_MIN, 101.0, dv), np.linspace(0.0, car.es_capacity_j, n_soc),
                default_grid(car).cmd_w)


def solve_refined(track: Track, car: CarParams, dv: float = 0.125, n_soc: int = 321,
                  soc0_frac: float = 0.5, fine_bisect: int = 10, terminal: bool = True) -> Solution:
    """solve() on a fine grid, with the harvest price found on the coarse grid first.

    The coarse price brackets the fine one, so only a few fine-grid solves are needed. Grid
    convergence on the demo circuit: dv 0.125 m/s with 321 charge levels changes the lap time by
    0.016 s from dv 0.25, and the DP prediction matches the replay to within 0.02 s. Ten fine
    bisection steps (four until 2026-11-13): at Bahrain four left an optimality gap of 0.056 s,
    ten 0.003 s (research log, 2026-11-13). terminal=False frees the charge at the end of the lap
    (a qualifying push lap with soc0_frac=1.0; research log, 2026-11-16).
    """
    coarse = solve(track, car, soc0_fracs=(soc0_frac,), max_bisect=10, terminal=terminal)
    rc = dp_car(car)
    tr = start_at_slowest_point(track, rc)
    c = compiled(tr, rc, grid_with(rc, dv, n_soc), terminal)
    budget = rc.harvest_per_lap_j
    attempt = _Bounded(lambda price: _attempt(c, rc, tr, soc0_frac * rc.es_capacity_j, price), budget)
    price = coarse.harvest_price_s_per_j
    sol, harvested = attempt(price)
    if harvested <= budget and price == 0.0:
        return attempt.stamp(sol)
    if harvested > budget:
        lo, hi = price, max(2.0 * price, 1e-7)
        while attempt(hi)[1] > budget:
            lo, hi = hi, 2.0 * hi
    else:
        lo, hi = 0.5 * price, price
        while lo > 1e-9 and attempt(lo)[1] <= budget:
            lo, hi = 0.5 * lo, lo
    return attempt.stamp(_priced(attempt, budget, lo, hi, fine_bisect))
