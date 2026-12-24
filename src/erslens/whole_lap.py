"""A second, independent way to solve a lap, used only to check the main solver.

The main solver (optimal.py) is dynamic programming on a grid of speeds and charges. This one has no grid: every point of the
lap is an unknown of one nonlinear program, solved by IPOPT through CasADi. Both use the simulator's step, so a lap from
one can be replayed in the other. IPOPT finds a local optimum, so it is started from the main solver's lap: it can show that
a lap is not the best one, never that it is. The FIA's power-cut rule is not included.

Needs `pip install casadi`, which the rest of the project does not.
"""
import numpy as np

from .params import CarParams
from .physics import G, braking_envelope
from .track import Track

M = 1e6      # MW, MJ
F = 1e4      # units of 10 kN
FIELDS = ("deploy", "harvest", "brake_harvest", "brake", "engine", "corner_harvest")


def _limits(track: Track, car: CarParams):
    target = np.roll(braking_envelope(track, car), -1)
    cda = np.where(np.asarray(track.straight_mode, bool), car.cda_straight, car.cda_corner)
    superclip = min(car.superclip_max_w, car.harvest_cap_w, car.ice_power_w) / M
    return target, cda, car.mass_kg + car.fuel_kg, superclip


def start_from(track: Track, car: CarParams, out: dict, soc0_j: float) -> np.ndarray:
    """The unknowns of the program at a lap of the main solver."""
    target, cda, mass, superclip = _limits(track, car)
    v = np.r_[out["v"], min(target[-1], out["v"][0])]
    deploy, harvest, dt = out["deploy"] / M, out["harvest"] / M, np.asarray(out["dt"])
    force = mass * (v[1:] ** 2 - v[:-1] ** 2) / (2 * track.ds) + 0.5 * car.rho * cda * v[:-1] ** 2 + car.crr * mass * G
    braking = force < 0
    braked = np.where(braking, np.minimum(harvest, -force * v[:-1] / M), 0.0)
    h = harvest - braked
    soc = soc0_j / M + np.r_[0.0, np.cumsum((car.eta_harvest * harvest - deploy / car.eta_deploy) * dt)]
    engine = np.where(braking, h, np.clip(force * v[:-1] / M - deploy + h, 0.0, car.ice_power_w / M))
    return np.concatenate([v, soc, deploy, h, braked, np.where(braking, -force / F, 0.0), engine, np.clip(h - superclip, 0.0, 1.0)])


def improve(track: Track, car: CarParams, out: dict, soc0_j: float, slack=(1e-4, 1e-5, 1e-6)) -> dict:
    """The nearest locally optimal lap to a lap of the main solver. slack is the tolerance on the either-or rules, tightened in turn."""
    import casadi as ca

    n, ds, eh, ed = track.n, track.ds, car.eta_harvest, car.eta_deploy
    target, cda, mass, superclip = _limits(track, car)
    v, soc = ca.MX.sym("v", n + 1), ca.MX.sym("soc", n + 1)
    d, h, b, brake, engine, over = (ca.MX.sym(k, n) for k in FIELDS)
    eps = ca.MX.sym("eps")
    here, there, kmh = v[:-1], v[1:], v[:-1] * 3.6
    dt = 2 * ds / (here + there)
    drive = (engine + d - h) * (M / F) / here
    drag = (0.5 * car.rho * cda * here**2 + car.crr * mass * G) / F
    ice = car.ice_power_w / M
    equal = [(there**2 - here**2 - 2 * ds * (drive - brake - drag) * F / mass) / 100,
             (soc[1:] - soc[:-1] - (eh * (h + b) - d / ed) * dt) * 10]
    at_most_0 = [
        drive - car.traction_max_n / F,
        b - brake * here * (F / M),
        b + h - car.harvest_cap_w / M,
        h - engine,
        d - (car.taper_a1_w - car.taper_b1_w_per_kmh * kmh) / M,
        d - (car.taper_a2_w - car.taper_b2_w_per_kmh * kmh) / M - ca.if_else(kmh < car.taper_knee_kmh, 10.0, 0.0),
        (d if car.engine_charges_in_corners else h + d + engine) * brake - eps,   # never the engine or motor against the brakes
        h * d - eps,
        (target - there) * (brake + ice - engine) - 10 * eps,    # full throttle unless at the corner limit
        h - superclip - over,
        (target - there) * over - 10 * eps,                      # above the super-clipping limit only at the corner limit
        ca.sum1(eh * (h + b) * dt) - car.harvest_per_lap_j / M,
    ]
    g = ca.vertcat(*equal, *at_most_0)
    lower = np.concatenate([np.zeros(2 * n), np.full(g.shape[0] - 2 * n, -np.inf)])
    v0, s0 = float(min(target[-1], out["v"][0])), soc0_j / M
    lo = np.concatenate([[v0], np.full(n, 5.0), [s0], np.zeros(n - 1), [s0], np.zeros(6 * n)])
    hi = np.concatenate([[v0], target, [s0], np.full(n, car.es_capacity_j / M), np.full(n, min(car.mguk_power_w, car.deploy_max_w) / M),
                         np.full(n, min(car.harvest_cap_w, car.ice_power_w) / M), np.full(n, car.harvest_cap_w / M), np.full(n, 20.0),
                         np.full(n, ice), np.ones(n)])
    program = {"x": ca.vertcat(v, soc, d, h, b, brake, engine, over), "f": ca.sum1(dt), "g": g, "p": eps}
    solver = ca.nlpsol("lap", "ipopt", program, {
        "print_time": 0, "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.max_iter": 1500, "ipopt.tol": 1e-8,
        "ipopt.mu_strategy": "monotone", "ipopt.mu_init": 1e-6, "ipopt.warm_start_init_point": "yes",
        "ipopt.bound_push": 1e-7, "ipopt.bound_frac": 1e-7, "ipopt.warm_start_bound_push": 1e-7})
    x = start_from(track, car, out, soc0_j)
    for e in slack:
        r = solver(x0=x, lbx=lo, ubx=hi, lbg=lower, ubg=np.zeros(g.shape[0]), p=e)
        x = r["x"]
    x = np.array(x).ravel()
    part = dict(zip(FIELDS, np.split(x[2 * n + 2:], len(FIELDS))))
    return {"lap_s": float(r["f"]), "converged": bool(solver.stats()["success"]), "v": x[:n],
            "cmd_w": (part["deploy"] - part["harvest"] - part["brake_harvest"]) * M}
