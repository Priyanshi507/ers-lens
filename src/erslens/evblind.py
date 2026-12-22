"""Battery energy an electric race car uses on a lap, from its speed alone.

The car's mass, drag area, peak drive power and peak regeneration power are given; everything else is drawn
from ranges fixed in PRIORS, so every result is a median with an 80% interval.
"""
from dataclasses import dataclass

import numpy as np

G = 9.81
SMOOTH_S = 0.6
DT = 0.05
DRAWS = 2000
PRIORS = {"mass": (0.98, 1.02),             # times the stated value
          "cda": (0.90, 1.10),              # times the stated value
          "crr": (0.010, 0.018),
          "corner_drag": (0.00, 0.10),      # extra resistance while cornering, share of m*g
          "rho": (1.12, 1.27),
          "eta_drive": (0.84, 0.94),        # battery to wheel
          "eta_regen": (0.78, 0.92),        # wheel to battery
          "regen_share": (0.50, 1.00),      # braking power sent to the motors, up to the peak
          "aux_w": (1e3, 6e3)}
PUBLIC_HZ = 3.7                             # OpenF1 car data: about this rate, whole km/h
CORNER_AY = 5.0                             # m/s2, above this the car counts as cornering when position is given


@dataclass
class Car:
    mass_kg: float
    cda_m2: float
    drive_max_w: float
    regen_max_w: float


def resample(time_s, speed_kmh, *others):
    """Uniform time grid and a centred quadratic fit for speed and acceleration."""
    t = np.asarray(time_s, float)
    grid = np.arange(t[0], t[-1], DT)
    v = np.interp(grid, t, np.asarray(speed_kmh, float) / 3.6)
    half = max(2, int(round(SMOOTH_S / 2 / DT)))
    k = np.arange(-half, half + 1)
    A = np.linalg.pinv(np.vander(k * DT, 3, increasing=True))
    p = np.pad(v, half, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(p, 2 * half + 1)
    out = [np.interp(grid, t, np.asarray(o, float)) for o in others]
    return grid, np.maximum(win @ A[0], 0.0), win @ A[1], *out


def public_quality(time_s, speed_kmh):
    """The same trace as Formula 1's public feed would carry it."""
    t = np.arange(time_s[0], time_s[-1], 1.0 / PUBLIC_HZ)
    return t, np.round(np.interp(t, time_s, speed_kmh))


def lateral(x, y, v):
    """Lateral acceleration from position; x and y in metres on the uniform grid."""
    half = int(round(1.0 / 2 / DT))
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    xs, ys = (np.convolve(np.pad(a, half, mode="edge"), kernel, mode="valid") for a in (x, y))
    heading = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs)))
    return np.abs(np.gradient(heading, DT)) * v


def draw(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {k: rng.uniform(lo, hi, n) for k, (lo, hi) in PRIORS.items()}


def battery_power(car: Car, v, a, slope, cornering, p: dict) -> np.ndarray:
    """Draws by time: watts out of the battery, negative while it charges."""
    q = {k: x[:, None] for k, x in p.items()}
    m = car.mass_kg * q["mass"]
    drag = 0.5 * q["rho"] * car.cda_m2 * q["cda"] * v**2
    force = m * a + drag + m * G * (q["crr"] + slope + q["corner_drag"] * cornering)
    wheel = force * v
    drive = np.minimum(np.maximum(wheel, 0.0) / q["eta_drive"], car.drive_max_w)
    regen = np.minimum(np.maximum(-wheel, 0.0) * q["regen_share"], car.regen_max_w) * q["eta_regen"]
    return drive - regen + q["aux_w"]


def estimate(car: Car, time_s, speed_kmh, elevation_m=None, x=None, y=None, draws: int = DRAWS, seed: int = 0) -> dict:
    extra = [c for c in (elevation_m, x, y) if c is not None]
    t, v, a, *rest = resample(time_s, speed_kmh, *extra)
    slope = np.zeros_like(v)
    if elevation_m is not None:
        s = np.cumsum(v) * DT
        slope = np.gradient(rest.pop(0), np.maximum(s, np.arange(len(s)) * 1e-6))
        slope = np.clip(np.convolve(np.pad(slope, 20, mode="edge"), np.ones(41) / 41, mode="valid"), -0.2, 0.2)
    ay = lateral(rest[0], rest[1], v) if x is not None and y is not None else np.zeros_like(v)
    power = battery_power(car, v, a, slope, (ay > CORNER_AY).astype(float), draw(draws, seed))
    curve = np.cumsum(power, axis=1) * DT / 3.6e6
    used = np.cumsum(np.maximum(power, 0.0), axis=1)[:, -1] * DT / 3.6e6
    q = [10, 50, 90]
    return {"net_kwh": np.percentile(curve[:, -1], q), "drawn_kwh": np.percentile(used, q),
            "recovered_kwh": np.percentile(used - curve[:, -1], q), "time_s": t, "curve_kwh": np.percentile(curve, q, axis=0)}
