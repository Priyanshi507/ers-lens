"""ERS-Lens Gauge, design D1 (research log 2026-12-20): each car's charge through a race from public data.

A hidden Markov model over racing laps on the nine race_plan charge levels. What a level predicts on each
straight comes from the lap-time-optimal solver; a constant per car and straight absorbs what finding 1 says
cannot be separated from charge (engine power against drag), so only lap-to-lap variation informs it.
"""
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

LEVELS_J = np.linspace(0.0, 4e6, 9)
FEATURES = ("top_speed_kmh", "end_speed_kmh")
SIGMA_FLOOR_KMH = 0.3   # OpenF1 speed is whole km/h; rounding alone has a standard deviation of 0.29


def transition_matrix(n: int = len(LEVELS_J), stay: float = 0.6, step: float = 0.2) -> np.ndarray:
    """A move off either end of the grid stays on the end level."""
    T = np.zeros((n, n))
    for i in range(n):
        T[i, i] += stay
        T[i, min(i + 1, n - 1)] += step
        T[i, max(i - 1, 0)] += step
    return T


MAX_GAP_M = 60.0          # as scripts/derate_analysis: a larger gap can hide a speed change
FROZEN_RUN = 10           # as scripts/derate_analysis: this many equal samples in a row
STALE_RUN = 4             # as scripts/derate_analysis: equal speeds where the car must be changing speed
STALE_MARGIN_KMH = 15.0   # as scripts/derate_analysis: below the top speed by this much, the car is not at a plateau


def equal_runs(v: np.ndarray, min_len: int = FROZEN_RUN) -> list[tuple[int, int]]:
    """(first, last) index of each run of at least min_len equal values in a row."""
    out, i = [], 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i]:
            j += 1
        if j - i + 1 >= min_len:
            out.append((i, j))
        i = j + 1
    return out


def window_features(distance_m: np.ndarray, speed_kmh: np.ndarray, start_m: float, end_m: float,
                    rpm: np.ndarray | None = None) -> tuple[tuple[float, float] | None, str]:
    """Top speed on a straight and the speed at its end point (amendment D1b).

    Purely kinematic, so it reads a solver lap and a real lap the same way, and lift-and-coast, super-clipping
    and an early lift all show in the end speed without deciding what the driver's throttle meant.
    rpm is given for real laps only, which are checked for stale speed (amendment D1d): 4 equal speeds in a
    row more than 15 km/h below the window's top speed, where the car must be speeding up or slowing down,
    or 10 equal samples in a row with rpm unchanged too, a repeated record. Equal speeds near the top speed
    with rpm alive are a car holding its speed and are kept.
    Returns (features, "ok") or (None, why the window cannot be read).
    """
    win = np.flatnonzero((distance_m >= start_m) & (distance_m <= end_m))
    if len(win) < 5:
        return None, "too_few_samples"
    d, v = distance_m[win], speed_kmh[win]
    edges = [d[0] - start_m, end_m - d[-1]]
    if max(edges) > MAX_GAP_M or (len(d) > 1 and np.diff(d).max() > MAX_GAP_M):
        return None, "telemetry_gap"
    if rpm is not None:
        r = rpm[win]
        if any(v[i] < v.max() - STALE_MARGIN_KMH for i, _ in equal_runs(v, STALE_RUN)):
            return None, "stale_speed"
        if any(len(np.unique(r[i:j + 1])) == 1 for i, j in equal_runs(v, FROZEN_RUN)):
            return None, "frozen_record"
    end = float(np.interp(end_m, distance_m, speed_kmh))
    return (float(v.max()), end), "ok"


def locate_point(laps: list[tuple[np.ndarray, np.ndarray]], values: np.ndarray,
                 grid_m: np.ndarray) -> tuple[float, float]:
    """Where on the lap an official timing speed is taken (amendment D1e): the grid distance at which the laps'
    own speeds differ least from it, by the median absolute difference over laps, and that median."""
    R = np.array([np.abs(np.interp(grid_m, d, v) - x) for (d, v), x in zip(laps, values)])
    med = np.median(R, axis=0)
    i = int(np.argmin(med))
    return float(grid_m[i]), float(med[i])


LAP_LENGTH_TOL = 0.02     # a race lap whose car data integrates further than this from the reference is not placed by it


def length_ok(lap_length_m: float, reference_length_m: float) -> bool:
    return abs(lap_length_m / reference_length_m - 1.0) <= LAP_LENGTH_TOL


def seconds_into(ref_distance_m: np.ndarray, ref_time_s: np.ndarray, d_m: float, lap_s: float) -> float:
    """When a lap of lap_s seconds passes distance d_m, taking the reference lap's share of its own time
    there (amendment D1f: for a lap whose car data cannot place it)."""
    return float(np.interp(d_m, ref_distance_m, ref_time_s)) / float(ref_time_s[-1]) * lap_s


def point_features(distance_m: np.ndarray, speed_kmh: np.ndarray, points_m: np.ndarray) -> np.ndarray:
    """(levels, points, features) from solver laps: the speed at each timing point as the first feature;
    the second is NaN, so the fit leaves it out."""
    out = np.full((speed_kmh.shape[0], len(points_m), len(FEATURES)), np.nan)
    for s in range(speed_kmh.shape[0]):
        out[s, :, 0] = np.interp(points_m, distance_m, speed_kmh[s])
    return out


def level_features(distance_m: np.ndarray, speed_kmh: np.ndarray, windows: list[tuple[float, float]]) -> np.ndarray:
    """(levels, straights, features) from solver laps given as (levels, points) arrays."""
    out = np.full((speed_kmh.shape[0], len(windows), len(FEATURES)), np.nan)
    for s in range(speed_kmh.shape[0]):
        for k, (a, b) in enumerate(windows):
            got, _ = window_features(distance_m, speed_kmh[s], a, b)
            if got is not None:
                out[s, k] = got
    return out


@dataclass
class Fit:
    offset: dict          # car -> (straights, features), from the car's most likely mode
    sigma: np.ndarray     # (straights, features)
    gamma: dict           # car -> (laps, levels): posterior of each lap's level, mixed over modes
    xi: dict              # car -> (laps - 1, levels, levels): posterior of consecutive pairs, mixed over modes
    modes: dict           # car -> list of (weight, log-likelihood, offset)
    loglik: float
    iterations: int


def fuel_features(F_start: np.ndarray, F_mid: np.ndarray, F_end: np.ndarray, n_laps: int,
                  fuel_kg: float, scale: float = 1.0) -> np.ndarray:
    """(laps, levels, straights, features): the level features at each lap's fuel load (amendment D1c).

    The solver laps are run at full, half and no race fuel; lap l carries fuel_kg * (1 - l / n_laps)
    (l from 0), burnt at a constant rate per lap, and its features are read piecewise linearly between them.
    """
    fuel = fuel_kg * (1.0 - np.arange(n_laps) / n_laps)
    half = fuel_kg / 2.0
    hi = (fuel >= half)[:, None, None, None]
    u_hi = ((fuel - half) / half)[:, None, None, None]
    u_lo = (fuel / half)[:, None, None, None]
    F = np.where(hi, F_mid[None] + u_hi * (F_start - F_mid)[None], F_end[None] + u_lo * (F_mid - F_end)[None])
    return F_mid[None] + scale * (F - F_mid[None])


def _emission_loglik(y: np.ndarray, F: np.ndarray, b: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """(laps, levels). F is (laps, levels, straights, features), b the car's offset (straights, features).
    Missing features (NaN) add nothing, so a lap without any carries the state only."""
    r = y[:, None] - F - b[None, None]
    ll = -0.5 * (r / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
    return np.nansum(np.where(np.isnan(r), np.nan, ll), axis=(2, 3))


def forward_backward(logB: np.ndarray, T: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    n, S = logB.shape
    with np.errstate(divide="ignore"):
        logT = np.log(T)
    la = np.empty((n, S))
    la[0] = np.log(prior) + logB[0]
    for t in range(1, n):
        la[t] = logsumexp(la[t - 1][:, None] + logT, axis=0) + logB[t]
    lb = np.zeros((n, S))
    for t in range(n - 2, -1, -1):
        lb[t] = logsumexp(logT + (logB[t + 1] + lb[t + 1])[None, :], axis=1)
    ll = float(logsumexp(la[-1]))
    gamma = np.exp(la + lb - ll)
    xi = np.exp(la[:-1, :, None] + logT[None] + (logB[1:] + lb[1:])[:, None, :] - ll)
    return gamma, xi, ll


def _offset_step(y: np.ndarray, gamma: np.ndarray, F: np.ndarray) -> np.ndarray:
    seen = ~np.isnan(y)
    n_seen = seen.sum(axis=0)
    expect = np.einsum("ls,lskf->lkf", gamma, F)
    return np.where(n_seen > 0, np.nansum(y - expect, axis=0) / np.maximum(n_seen, 1), 0.0)


def _car_em(y, F, b, sigma, T, prior, n_iter, tol):
    prev = -np.inf
    for _ in range(n_iter):
        gamma, xi, ll = forward_backward(_emission_loglik(y, F, b, sigma), T, prior)
        if ll - prev < tol * max(1.0, abs(ll)):
            break
        prev = ll
        b = _offset_step(y, gamma, F)
    return b, gamma, xi, ll


def fit(Y: dict, F: np.ndarray, T: np.ndarray | None = None, n_iter: int = 500, tol: float = 1e-8) -> Fit:
    """Y: car -> (laps, straights, features), NaN where a lap or straight is not used, every car with the
    race's laps. F: (levels, straights, features), or (laps, levels, straights, features) when the level
    features change over the race (fuel_features). A straight or feature the solver could not read (NaN at
    any level or lap) is dropped.

    1. EM over all cars for the offsets and the per-straight noise.
    2. With that noise fixed, each car's EM is restarted from the offset that puts its laps at each of the
       levels in turn. Where the solver's features change evenly with charge, shifting every lap up a level
       and the offset down fits about as well, so EM alone would pick one shift and report bands narrower
       than the data allow (amendment D1a). The car's posterior mixes the distinct solutions by likelihood.
    """
    n_laps = next(iter(Y.values())).shape[0]
    if F.ndim == 3:
        F = np.broadcast_to(F, (n_laps, *F.shape))
    S = F.shape[1]
    T = transition_matrix(S) if T is None else T
    prior = np.full(S, 1.0 / S)
    usable = ~np.isnan(F).any(axis=(0, 1))
    F = np.where(usable[None, None], F, 0.0)
    Y = {c: np.where(usable[None], y, np.nan) for c, y in Y.items()}

    def start(y, s):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # a straight a car never used
            return np.nan_to_num(np.nanmean(y - F[:, s], axis=0))

    mid = S // 2
    b = {c: start(y, mid) for c, y in Y.items()}
    resid = np.concatenate([(y - F[:, mid] - b[c][None]) for c, y in Y.items()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sigma = np.maximum(np.nan_to_num(np.nanstd(resid, axis=0), nan=1.0), SIGMA_FLOOR_KMH)
    shape = F.shape[2:]
    prev, it = -np.inf, 0
    for it in range(1, n_iter + 1):
        num, den, total = np.zeros(shape), np.zeros(shape), 0.0
        for c, y in Y.items():
            gamma, _, ll = forward_backward(_emission_loglik(y, F, b[c], sigma), T, prior)
            total += ll
            b[c] = _offset_step(y, gamma, F)
            r2 = np.einsum("ls,lskf->lkf", gamma, (y[:, None] - F - b[c][None, None]) ** 2)
            num += np.where(np.isnan(y), 0.0, r2).sum(axis=0)
            den += (~np.isnan(y)).sum(axis=0)
        sigma = np.maximum(np.sqrt(np.where(den > 0, num / np.maximum(den, 1), sigma ** 2)), SIGMA_FLOOR_KMH)
        if total - prev < tol * max(1.0, abs(total)):
            prev = total
            break
        prev = total
    offset, gam, xis, modes, total = {}, {}, {}, {}, 0.0
    for c, y in Y.items():
        found = []
        for s in range(S):
            bc, g, x, ll = _car_em(y, F, start(y, s), sigma, T, prior, n_iter, tol)
            if not any(np.allclose(bc, f[0], atol=1e-3) for f in found):
                found.append((bc, g, x, ll))
        lls = np.array([f[3] for f in found])
        w = np.exp(lls - logsumexp(lls))
        gam[c] = sum(wi * f[1] for wi, f in zip(w, found))
        xis[c] = sum(wi * f[2] for wi, f in zip(w, found))
        best = int(np.argmax(lls))
        offset[c] = found[best][0]
        modes[c] = [(float(wi), float(f[3]), f[0]) for wi, f in zip(w, found)]
        total += float(logsumexp(lls))
    return Fit(offset, sigma, gam, xis, modes, total, it)


def recovery(F: np.ndarray, sigma: np.ndarray, seen: np.ndarray, n_rep: int = 5, offset_sd: float = 5.0,
             seed: int = 0) -> dict:
    """How well the fit can recover charge it did not see (amendment D1h): cars get charge paths drawn
    from the model's own transition matrix, readings F[lap, level] plus a car offset plus noise sigma
    where the race had a reading (seen: cars, laps, straights, features), and the fit is scored against
    the truth over every car-lap: Spearman between posterior median and true charge pooled over cars (as
    G1 pools readings), the share of true levels inside the 10-90% band, and the band's median width.
    An upper bound: real charge does not follow the model's transition matrix, and real noise is not
    Gaussian."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    n_cars, n_laps = seen.shape[:2]
    S = len(LEVELS_J)
    T = transition_matrix(S)
    out = {"spearman": [], "coverage_80": [], "width_80_mj": []}
    for _ in range(n_rep):
        Y, truth = {}, {}
        for c in range(n_cars):
            s = [int(rng.integers(S))]
            for _ in range(n_laps - 1):
                s.append(int(rng.choice(S, p=T[s[-1]])))
            s = np.array(s)
            off = rng.normal(0, offset_sd, size=F.shape[2:])
            y = F[np.arange(n_laps), s] + off[None] + rng.normal(0, 1, size=seen.shape[1:]) * sigma[None]
            Y[c], truth[c] = np.where(seen[c], y, np.nan), s
        fit_ = fit(Y, F)
        med, tru, inside, width = [], [], [], []
        for c in Y:
            if not np.isfinite(Y[c]).any():
                continue
            for lap in range(n_laps):
                gam = fit_.gamma[c][lap]
                q10, q50, q90 = (weighted_quantile(LEVELS_J, gam, q) for q in (0.1, 0.5, 0.9))
                med.append(q50)
                tru.append(LEVELS_J[truth[c][lap]])
                inside.append(q10 <= LEVELS_J[truth[c][lap]] <= q90)
                width.append(q90 - q10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # a constant median, when nothing is learnt
            rho = spearmanr(med, tru).statistic
        out["spearman"].append(0.0 if not np.isfinite(rho) else float(rho))
        out["coverage_80"].append(float(np.mean(inside)))
        out["width_80_mj"].append(float(np.median(width)) / 1e6)
    return {k: (float(np.mean(v)), float(np.min(v)), float(np.max(v))) for k, v in out.items()}


def lap_position(lap: int, d_m: float, n_laps: int, d_slow_m: float, length_m: float) -> tuple[int, int, float]:
    """Which solver lap a reading falls in, as (from-lap index, to-lap index, fraction through it).

    A solver lap runs from the slowest point to the slowest point (optimal.start_at_slowest_point), and a
    racing lap's level is its charge there. Laps are numbered from 1; indices are 0-based.
    """
    i = lap - 1
    if d_m >= d_slow_m:
        a, u = i, (d_m - d_slow_m) / length_m
    else:
        a, u = i - 1, (d_m - d_slow_m + length_m) / length_m
    if a < 0:   # before the first slowest point of the race: only the first lap's level is known
        return 0, 0, float(u)
    a = min(a, n_laps - 1)
    return a, min(a + 1, n_laps - 1), float(u)


def reading_samples(gamma: np.ndarray, xi: np.ndarray, lap: int, d_m: float, charge_j: np.ndarray,
                    distance_m: np.ndarray, d_slow_m: float, length_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Charge values and their posterior weights at one reading: each pair of levels (a, b) gives level a's
    neutral-lap charge at d_m plus a straight line from a to b over the solver lap (D1)."""
    a, b, u = lap_position(lap, d_m, gamma.shape[0], d_slow_m, length_m)
    shape = np.array([np.interp(d_m, distance_m, charge_j[s]) for s in range(charge_j.shape[0])])
    levels = LEVELS_J[: charge_j.shape[0]]
    if b > a:
        w = xi[a]
    else:
        w = np.diag(gamma[a])
    values = shape[:, None] + u * (levels[None, :] - levels[:, None])
    return values.ravel(), w.ravel() / w.sum()


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][min(np.searchsorted(cum, q * cum[-1]), len(cum) - 1)])
