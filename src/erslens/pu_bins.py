"""Power-unit health monitor, design A3 (docs/research_log.md, 2026-12-15): acceleration per 10 km/h
speed bin on each lap's flat-out runs, against the other cars on the same lap, straight and bin, on laps
where no car could have had Overtake, monitored with a one-sided CUSUM.

Everything here works on tables already in memory; scripts/pu_health_a3.py fetches the races.
"""
import math
import re

import numpy as np
import pandas as pd

from . import pu_gates as pg
from .overtake import gaps_ahead, line_crossings

BIN_LOW_KMH = 150.0
BIN_HIGH_KMH = 300.0
BIN_KMH = 10.0
MIN_OTHERS = 5
MIN_CELLS = 3
REF_LAPS = 5
DETECTION_GAP_S = 1.0
MARGIN_S = 1.0
K = 0.5
Z_CAP = 4.0
H_GRID = tuple(np.arange(3.5, 20.0 + 1e-9, 0.5).round(1))
H_TARGET = 0.02
EPISODE_GAP = 5
HEALTHY_MIN_X = 10
PH2_LIMIT = 0.05
WINDOW = 3
C1_EARLIER = 5
C1_MIN_LAPS = 10
C1_SHARE_FACTOR = 0.75
PH1_MIN_INCIDENTS = 4
WET = ("INTERMEDIATE", "WET")

LOW_GRIP = re.compile(r"\bLOW GRIP\b")
LOW_GRIP_ENDS = re.compile(r"\bEND|\bNO LONGER\b|\bLIFTED\b|\bCANCEL|\bWITHDRAWN\b")


def bins(low: float = BIN_LOW_KMH, high: float = BIN_HIGH_KMH, width: float = BIN_KMH) -> list[tuple[float, float]]:
    edges = np.arange(low, high + 1e-9, width)
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]


def bin_times(arrays: dict, found: list, table: pd.DataFrame, edges: list[tuple[float, float]]) -> list[dict]:
    """Valid bin times of one lap: for each straight with a flat-out run and each bin, the time from the
    run first reaching the bin's lower edge to first reaching its upper edge, with A2's validity rules
    (pu_gates.gate_time); bins it rejects are left out."""
    out = []
    for i, s in enumerate(table.itertuples()):
        run = found[i]
        if run is None:
            continue
        peak = arrays["v"][run[0]:run[1] + 1].max()
        for b, (lo, hi) in enumerate(edges):
            if hi > peak:
                break
            t, status = pg.gate_time(arrays, run, s.start_m, s.end_m, lo, hi)
            if status == "ok" and t > 0:
                out.append({"straight": i, "bin": b, "time_s": float(t)})
    return out


def crossings(laps: pd.DataFrame) -> pd.DataFrame:
    """Control Line crossings rebuilt from exact lap durations (Overtake audit amendment A5), one row per
    car and the lap the crossing starts. Lap 1 starts from the grid, not from a crossing, so it has none;
    each car's last timed lap adds the crossing that ends it."""
    laps = laps[laps["date_start"].notna() | laps["lap_duration"].notna()].copy()
    laps["t"] = line_crossings(laps)
    rows = laps[laps["lap_number"] > 1][["driver_number", "lap_number", "t"]].values.tolist()
    for car, g in laps.sort_values("lap_number").groupby("driver_number"):
        last = g.iloc[-1]
        if pd.notna(last["t"]) and pd.notna(last["lap_duration"]):
            end = last["t"] + pd.to_timedelta(float(last["lap_duration"]), unit="s")
            rows.append([car, last["lap_number"] + 1, end])
    out = pd.DataFrame(rows, columns=["car", "lap", "t"])
    out["t"] = pd.to_datetime(out["t"], utc=True)
    out = out.dropna(subset=["t"]).astype({"car": int, "lap": int}).reset_index(drop=True)
    # The first crossing of the race has no car ahead of it.
    out["gap_s"] = gaps_ahead(out["t"]).fillna(np.inf)
    return out


def disabled_throughout(t0: pd.Timestamp, t1: pd.Timestamp, enabled) -> bool:
    return not any(a < t1 and b > t0 for a, b in enabled)


def clear_laps(cross: pd.DataFrame, windows: pd.DataFrame, enabled, detection_gap: float = DETECTION_GAP_S,
               margin: float = MARGIN_S) -> set[tuple[int, int]]:
    """(car, lap) pairs on which the car could not have had Overtake: its gap to the car ahead is at
    least detection_gap + margin at the crossings that start laps n-1, n and n+1, or Overtake was disabled
    from the start of lap n-1 to the end of lap n. windows: columns car, lap, start, end."""
    gap = cross.set_index(["car", "lap"])["gap_s"]
    gap = gap[~gap.index.duplicated()].to_dict()
    span = windows.set_index(["car", "lap"])
    span = span[~span.index.duplicated()]
    starts, ends = span["start"].to_dict(), span["end"].to_dict()
    need = detection_gap + margin
    out = set()
    for car, lap in span.index:
        g = [gap.get((car, n)) for n in (lap - 1, lap, lap + 1)]
        if all(v is not None and not math.isnan(v) and v >= need for v in g):
            out.add((car, lap))
        elif (car, lap - 1) in starts and disabled_throughout(starts[(car, lap - 1)], ends[(car, lap)], enabled):
            out.add((car, lap))
    return out


def wet_laps(compounds: pd.DataFrame) -> set[int]:
    """Lap numbers on which any car ran intermediate or wet tyres. compounds: columns lap, compound."""
    c = compounds.dropna(subset=["compound"])
    return set(c.loc[c["compound"].str.upper().isin(WET), "lap"].astype(int))


def low_grip_periods(messages: list[dict], session_end: pd.Timestamp) -> tuple[list[tuple], list[str]]:
    """Periods of declared Low Grip Conditions: from a race-control message naming LOW GRIP to the first
    later one naming it with an end word, or to the end of the session. Also returns every such message,
    printed so the wording can be checked."""
    msgs = sorted((m for m in messages if LOW_GRIP.search((m.get("message") or "").upper())), key=lambda m: m["date"])
    out, start = [], None
    for m in msgs:
        text = m["message"].upper()
        if LOW_GRIP_ENDS.search(text):
            if start is not None:
                out.append((start, pd.Timestamp(m["date"])))
                start = None
        elif start is None:
            start = pd.Timestamp(m["date"])
    if start is not None:
        out.append((start, session_end))
    return out, [f"{m['date']}: {m['message']}" for m in msgs]


def in_periods(start: pd.Timestamp, end: pd.Timestamp, periods) -> bool:
    return any(a <= end and b >= start for a, b in periods)


def _others_median_log(values: np.ndarray) -> np.ndarray:
    logs = np.log(values)
    return np.array([logs[i] - math.log(np.median(np.delete(values, i))) for i in range(len(values))])


def cells(rows: pd.DataFrame, min_others: int = MIN_OTHERS) -> pd.DataFrame:
    """rows: bin times of clear laps, columns car, lap, straight, bin, time_s. Adds s, the log of the
    car's bin time over the median of the other cars' times in that bin, straight and lap, where there
    are at least min_others of them; other rows are dropped."""
    out = []
    for _, g in rows.groupby(["straight", "lap", "bin"]):
        if len(g) - 1 >= min_others:
            out.append(g.assign(s=_others_median_log(g["time_s"].to_numpy(dtype=float))))
    cols = list(rows.columns) + ["s"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def lap_x(cell_rows: pd.DataFrame, min_cells: int = MIN_CELLS) -> pd.DataFrame:
    """Per car and lap with at least min_cells cells: x, the median of s, and the number of cells."""
    if cell_rows.empty:
        return pd.DataFrame(columns=["car", "lap", "x", "cells"])
    g = cell_rows.groupby(["car", "lap"])["s"].agg(x="median", cells="size").reset_index()
    return g[g["cells"] >= min_cells].reset_index(drop=True)


def lap_time_y(rows: pd.DataFrame, min_others: int = MIN_OTHERS) -> pd.DataFrame:
    """The baseline signal. rows: clear laps, columns car, lap, lap_s. Per car and lap: y, the log of its
    lap time over the median of the other cars' on that lap, where there are at least min_others."""
    out = []
    for _, g in rows.dropna(subset=["lap_s"]).groupby("lap"):
        if len(g) - 1 >= min_others:
            out.append(g.assign(y=_others_median_log(g["lap_s"].to_numpy(dtype=float))))
    return (pd.concat(out, ignore_index=True)[["car", "lap", "y"]] if out
            else pd.DataFrame(columns=["car", "lap", "y"]))


def noise_scale(series: list[np.ndarray]) -> float:
    """A2's rule: the median over car-races of sd(lap-to-lap change)/sqrt(2), car-races with at least
    three values."""
    return pg.prior_scale(series)


def cusum(x: np.ndarray, sigma: float, h: float, ref_laps: int = REF_LAPS, k: float = K,
          cap: float = Z_CAP) -> tuple[np.ndarray, np.ndarray]:
    """One-sided CUSUM for a car getting slower. The reference is the median of the first ref_laps
    values; monitoring starts after them. z = (x - reference)/sigma, capped at cap; S = max(0, S + z - k);
    an alarm when S > h, and S is reset to 0 after it. Returns S on each step (NaN before monitoring
    starts, the value that raised an alarm on an alarm step) and the alarm flags."""
    if not sigma > 0:
        raise ValueError(f"the noise scale must be positive, got {sigma}")
    x = np.asarray(x, dtype=float)
    s_out = np.full(len(x), np.nan)
    flags = np.zeros(len(x), bool)
    if len(x) <= ref_laps:
        return s_out, flags
    ref = float(np.median(x[:ref_laps]))
    s = 0.0
    for i in range(ref_laps, len(x)):
        z = min((x[i] - ref) / sigma, cap)
        s = max(0.0, s + z - k)
        s_out[i] = s
        if s > h:
            flags[i] = True
            s = 0.0
    return s_out, flags


def episodes(alarm_laps: list[int], gap: int = EPISODE_GAP) -> list[list[int]]:
    """First and last lap of each episode: an alarm less than `gap` laps after the previous one belongs
    to its episode."""
    out = []
    for lap in sorted(alarm_laps):
        if out and lap - out[-1][1] < gap:
            out[-1][1] = lap
        else:
            out.append([lap, lap])
    return out


def false_alarm_rate(series: list[tuple[np.ndarray, np.ndarray]], sigma: float, h: float) -> tuple[int, int]:
    """series: (laps, x) of each healthy car-race. Alarm episodes and car-races."""
    n = 0
    for laps, x in series:
        _, flags = cusum(x, sigma, h)
        n += len(episodes(list(np.asarray(laps)[flags])))
    return n, len(series)


def choose_h(series: list[tuple[np.ndarray, np.ndarray]], sigma: float, grid=H_GRID,
             target: float = H_TARGET) -> tuple[float | None, list[dict]]:
    """The smallest h on the grid at which alarm episodes on healthy car-races are at most target per
    car-race, with the rate at every h; None if no h meets it."""
    table, chosen = [], None
    for h in grid:
        k, n = false_alarm_rate(series, sigma, h)
        rate = k / n if n else float("nan")
        table.append({"h": float(h), "episodes": k, "car_races": n, "rate": rate})
        if chosen is None and n and rate <= target:
            chosen = float(h)
    return chosen, table


def c1_share(development_share: float) -> float:
    """Three quarters of the pooled development coverage, rounded down to 5%."""
    return math.floor(development_share * C1_SHARE_FACTOR * 20 + 1e-9) / 20


def window_ready(x_laps: list[int], problem: int | None) -> bool:
    return pg.window_ready(x_laps, problem, window=WINDOW, earlier=C1_EARLIER)


def c1(green: int, with_x: int, ready: dict, threshold: float) -> dict:
    """ready: grade-A incident id -> window ready, for incidents whose car completed C1_MIN_LAPS laps."""
    share = with_x / green if green else 0.0
    n, r = len(ready), sum(ready.values())
    return {"green": green, "with_x": with_x, "share": share, "threshold": threshold, "windows": ready,
            "pass": share >= threshold and 2 * r >= n}


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def binomial_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a proportion k of n."""
    a = (1 - level) / 2
    lower = 0.0 if k == 0 else pg._solve(lambda p: 1 - _binom_cdf(k - 1, n, p) < a, 0.0, 1.0)
    upper = 1.0 if k == n else pg._solve(lambda p: _binom_cdf(k, n, p) > a, 0.0, 1.0)
    return lower, upper


def ph1(alarm_laps: dict, problem: dict) -> dict:
    """alarm_laps and problem: incident id -> alarm laps and problem lap, for grade-A incidents with a
    ready window. Passes if at least half are flagged within WINDOW laps up to the problem lap; no
    verdict with fewer than PH1_MIN_INCIDENTS."""
    hits = {k: any(p - WINDOW < a <= p for a in alarm_laps.get(k, [])) for k, p in problem.items()}
    n, k = len(hits), sum(hits.values())
    verdict = None if n < PH1_MIN_INCIDENTS else bool(2 * k >= n)
    return {"hits": hits, "flagged": k, "incidents": n,
            "interval_95": list(binomial_interval(k, n)) if n else None, "pass": verdict}


def ph2(per_race: dict) -> dict:
    return pg.ph2(per_race, limit=PH2_LIMIT)
