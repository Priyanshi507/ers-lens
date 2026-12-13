"""Power-unit health monitor, amendment A2 (docs/research_log.md, 2026-12-12): the time a car takes to
accelerate between two speed gates on the flat-out part of each straight, referenced to its own
previous laps and then to the median of the field, and the checks registered with it.

Everything here works on tables already in memory; scripts/pu_health_a2.py fetches the races.
"""
import math

import numpy as np
import pandas as pd

from . import pu_health as ph
from .overtake import straights as find_straights
from .throttle import full_throttle_mask

LOWER_Q = 0.90
UPPER_Q = 0.10
MARGIN_KMH = 10.0
ROUND_KMH = 10.0
TOP_KMH = 280.0
MIN_SPAN_KMH = 40.0
MAX_GAP_M = 60.0
STALE_RUN = 4
STALE_MARGIN_KMH = 15.0
REF_LAPS = 5
MIN_FIELD = 5
PH2_LIMIT = 0.05
C1_SHARE = 0.5
C1_WINDOWS = 3
C1_EARLIER = 4
WINDOW = 3

STATUSES = ("ok", "short", "outside", "gap", "stale", "no_run", "missing")


def straights(ref: pd.DataFrame, ds: float = 5.0) -> pd.DataFrame:
    """Straights of ph.MIN_STRAIGHT_M or more on the reference lap that do not cross the control line,
    as the pilot's bands used them."""
    d = ref["distance_m"].to_numpy(dtype=float)
    st = find_straights(d, ref["speed_kmh"].to_numpy(dtype=float), ref["throttle"].to_numpy(dtype=float),
                        float(d[-1]), [], min_m=ph.MIN_STRAIGHT_M, ds=ds)
    if st.empty:
        return pd.DataFrame(columns=["start_m", "end_m"], dtype=float)
    st = st[st["end_m"] > st["start_m"]]
    return st[["start_m", "end_m"]].astype(float).reset_index(drop=True)


def flat_run(d: np.ndarray, flat: np.ndarray, start_m: float, end_m: float) -> tuple[int, int] | None:
    """First and last index of the longest unbroken run of flat-out samples inside the straight,
    longest by distance; None if no sample inside it is flat out."""
    ok = flat & (d >= start_m) & (d <= end_m)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    runs = [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]
    if not runs:
        return None
    return max(runs, key=lambda r: (d[r[1]] - d[r[0]], -r[0]))


def lap_arrays(lap: pd.DataFrame, lap_length_m: float) -> dict:
    """Distance scaled to the reference lap length, time, speed and the flat-out mask of one lap."""
    d = lap["distance_m"].to_numpy(dtype=float)
    return {"d": d * lap_length_m / d[-1], "t": lap["time_s"].to_numpy(dtype=float),
            "v": lap["speed_kmh"].to_numpy(dtype=float),
            "flat": full_throttle_mask(lap["throttle"].to_numpy(dtype=float), lap["brake"].to_numpy(dtype=bool))}


def runs(arrays: dict, table: pd.DataFrame) -> list[tuple[int, int] | None]:
    """flat_run on each straight of the table, None where the lap does not cover the straight."""
    d = arrays["d"]
    return [flat_run(d, arrays["flat"], s.start_m, s.end_m) if d[0] <= s.start_m and d[-1] >= s.end_m
            else None for s in table.itertuples()]


def gates(samples: pd.DataFrame) -> pd.DataFrame:
    """samples: one row per green lap and straight with a flat-out run, columns straight, start_kmh
    (speed at the run's first sample) and peak_kmh (its highest speed). Returns per straight the lower
    and upper gate and whether the straight is used."""
    rows = []
    for straight, g in samples.groupby("straight"):
        lower = math.ceil((np.quantile(g["start_kmh"], LOWER_Q) + MARGIN_KMH) / ROUND_KMH) * ROUND_KMH
        upper = min(math.floor((np.quantile(g["peak_kmh"], UPPER_Q) - MARGIN_KMH) / ROUND_KMH) * ROUND_KMH, TOP_KMH)
        rows.append({"straight": int(straight), "lower_kmh": float(lower), "upper_kmh": float(upper),
                     "laps": len(g), "used": upper - lower >= MIN_SPAN_KMH})
    return pd.DataFrame(rows, columns=["straight", "lower_kmh", "upper_kmh", "laps", "used"])


def _cross(t: np.ndarray, v: np.ndarray, k: int, speed: float) -> float:
    return float(t[k - 1] + (speed - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1]))


def gate_time(arrays: dict, run: tuple[int, int] | None, start_m: float, end_m: float,
              lower: float, upper: float) -> tuple[float, str]:
    """Time from the speed first reaching `lower` inside the straight to first reaching `upper`, by
    linear interpolation, and a status: ok; missing (the lap does not cover the straight); no_run (no
    flat-out sample in it); short (the run ends below the upper gate); outside (a crossing is not
    bracketed by samples of the run); gap (two samples from the one before the lower crossing to the
    upper crossing are more than MAX_GAP_M apart); stale (STALE_RUN equal speeds in a row there, more
    than STALE_MARGIN_KMH below the run's peak)."""
    d, t, v = arrays["d"], arrays["t"], arrays["v"]
    if d[0] > start_m or d[-1] < end_m:
        return np.nan, "missing"
    if run is None:
        return np.nan, "no_run"
    a, b = run
    peak = v[a:b + 1].max()
    if peak < upper:
        return np.nan, "short"
    inside = np.flatnonzero((d >= start_m) & (d <= end_m))
    k = next((i for i in inside if v[i] >= lower), None)
    m = next((i for i in inside if v[i] >= upper), None)
    if k is None or m is None or k - 1 < a or m > b:
        return np.nan, "outside"
    if np.diff(d[k - 1:m + 1]).max() > MAX_GAP_M:
        return np.nan, "gap"
    seg = v[k - 1:m + 1]
    low = seg < peak - STALE_MARGIN_KMH
    same = 1
    for i in range(1, len(seg)):
        same = same + 1 if low[i] and low[i - 1] and seg[i] == seg[i - 1] else 1
        if same >= STALE_RUN:
            return np.nan, "stale"
    return _cross(t, v, m, upper) - _cross(t, v, k, lower), "ok"


def own_s1(gate_rows: pd.DataFrame) -> pd.Series:
    """gate_rows: columns car, straight, lap, gate_s (NaN where not ok). s1 per row: the gate time
    minus the median of the car's previous REF_LAPS valid gate times on that straight."""
    out = pd.Series(np.nan, index=gate_rows.index)
    for _, g in gate_rows.sort_values("lap").groupby(["car", "straight"]):
        out.loc[g.index] = ph.own_reference(g["gate_s"], g["gate_s"].notna(), n=REF_LAPS)
    return out


def field_s2(rows: pd.DataFrame) -> pd.Series:
    """rows: columns car, straight, lap, s1. s2 per row: s1 minus the median s1 of the other cars with
    an s1 on the same straight and lap number, NaN unless there are at least MIN_FIELD of them."""
    out = pd.Series(np.nan, index=rows.index)
    have = rows[rows["s1"].notna()]
    for _, g in have.groupby(["straight", "lap"]):
        if len(g) - 1 < MIN_FIELD:
            continue
        s = g["s1"].to_numpy()
        out.loc[g.index] = [s[i] - np.median(np.delete(s, i)) for i in range(len(s))]
    return out


def lap_x(rows: pd.DataFrame) -> pd.DataFrame:
    """rows: columns car, lap, s1, s2. Per car and lap with at least one s2: x, the mean s2 over the
    straights valid on that lap; s1, the mean s1 over the same straights; and how many there were."""
    ok = rows[rows["s2"].notna()]
    out = ok.groupby(["car", "lap"]).agg(x=("s2", "mean"), s1=("s1", "mean"), straights=("s2", "size"))
    return out.reset_index()


def prior_scale(x_by_car: list[np.ndarray]) -> float:
    """The median over cars of the sample standard deviation of x's lap-to-lap differences divided by
    sqrt(2), the noise of one lap if the noise is independent; cars with fewer than three x values are
    left out."""
    per_car = [np.std(np.diff(x), ddof=1) / math.sqrt(2) for x in x_by_car if len(x) >= 3]
    return float(np.median(per_car))


def prior(scale: float) -> tuple:
    """The pilot's Normal-Gamma prior with its scale sqrt(beta / alpha), 0.1 s in the pilot, set to
    `scale`."""
    mu, kappa, alpha, _ = ph.PRIOR
    return (mu, kappa, alpha, alpha * scale ** 2)


def coverage(green: pd.DataFrame, x: pd.DataFrame) -> dict:
    """green: one row per green car-lap with telemetry (columns car, lap); x: lap_x output."""
    got = green.merge(x[["car", "lap"]], on=["car", "lap"], how="inner")
    return {"green": len(green), "with_x": len(got),
            "share": float(len(got) / len(green)) if len(green) else 0.0}


def window_ready(x_laps: list[int], problem: int | None, window: int = WINDOW, earlier: int = C1_EARLIER) -> bool:
    """Whether a lap of the window (the `window` laps up to and including the problem lap) has an x
    with at least `earlier` x laps before it."""
    if problem is None:
        return False
    laps = sorted(x_laps)
    return any(problem - window < lap <= problem and i >= earlier for i, lap in enumerate(laps))


def c1(cov: dict, ready: dict) -> dict:
    return {"share": cov["share"], "with_x": cov["with_x"], "green": cov["green"], "windows": ready,
            "pass": cov["share"] >= C1_SHARE and sum(ready.values()) >= C1_WINDOWS}


def _poisson_cdf(k: int, mu: float) -> float:
    if mu == 0:
        return 1.0
    term = total = math.exp(-mu)
    for i in range(1, k + 1):
        term *= mu / i
        total += term
    return min(total, 1.0)


def _solve(f, lo: float, hi: float) -> float:
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) else (lo, mid)
    return (lo + hi) / 2


def poisson_interval(k: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) interval for the mean of a Poisson count k."""
    a = (1 - level) / 2
    hi_end = k + 10 + 10 * math.sqrt(k + 1)
    lower = 0.0 if k == 0 else _solve(lambda mu: 1 - _poisson_cdf(k - 1, mu) < a, 0.0, hi_end)
    upper = _solve(lambda mu: _poisson_cdf(k, mu) > a, 0.0, hi_end)
    return lower, upper


def ph2(per_race: dict, limit: float = PH2_LIMIT) -> dict:
    """per_race: race -> (alarm episodes on healthy cars, healthy cars the detector could alarm on).
    Passes when the pooled rate per car per race is at most `limit`."""
    k = sum(e for e, _ in per_race.values())
    n = sum(c for _, c in per_race.values())
    lo, hi = poisson_interval(k)
    rate = k / n if n else float("nan")
    return {"per_race": per_race, "episodes": k, "car_races": n, "rate": rate,
            "interval_95": [lo / n, hi / n] if n else None, "pass": bool(n and rate <= limit)}
