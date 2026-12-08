"""Overtake audit: which car had Overtake on which stretch, and what the rules allow on each straight.

Design and predictions: research log 2026-12-08 (OA1-OA6, V1-V2, amendments A1-A4). Rules: Section B
Iss 09 B7.2.2-B7.2.3, Section C Iss 21 C5.2.8; per-race values in configs/overtake_2026.yaml.
"""
import re

import numpy as np
import pandas as pd

from .params import CarParams
from .physics import G, mguk_cap_kmh

ENABLE = re.compile(r"\bOVERTAKE ENABLED\b")
DISABLE = re.compile(r"\bOVERTAKE DISABLED\b|SAFETY CAR DEPLOYED|\bRED FLAG\b")
FOR_ONE_CAR = re.compile(r"\bCAR \d+\b")


def overtake_car(car: CarParams) -> CarParams:
    """C5.2.8 ii: 7100 - 20v kW below 355 km/h, zero above, under the C5.2.7 cap."""
    return car.with_(taper_a1_w=7.1e6, taper_b1_w_per_kmh=2e4, taper_knee_kmh=355.0,
                     taper_a2_w=0.0, taper_b2_w_per_kmh=0.0)


def overtake_messages(messages: list[dict]) -> list[dict]:
    """Race-control messages that switch Overtake for every car, oldest first."""
    out = []
    for m in messages:
        text = (m.get("message") or "").upper()
        if FOR_ONE_CAR.search(text):
            continue
        if ENABLE.search(text) or DISABLE.search(text) or m.get("flag") == "RED":
            out.append({"date": pd.Timestamp(m["date"]), "message": text})
    return sorted(out, key=lambda m: m["date"])


def enabled_intervals(messages: list[dict], end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Periods when Overtake is enabled: disabled until the first OVERTAKE ENABLED (B7.2.2 b), then
    disabled again by OVERTAKE DISABLED, a Safety Car or VSC deployment or a red flag until the next
    OVERTAKE ENABLED (B7.2.2 c-e)."""
    out, start = [], None
    for m in overtake_messages(messages):
        if ENABLE.search(m["message"]):
            start = m["date"] if start is None else start
        elif start is not None:
            out.append((start, m["date"]))
            start = None
    if start is not None:
        out.append((start, end))
    return out


def enabled_through(t0: pd.Timestamp, t1: pd.Timestamp, intervals) -> bool:
    return any(a <= t0 and t1 <= b for a, b in intervals)


def line_time(tel: pd.DataFrame, start: pd.Timestamp, centreline_m: float, line_m: float) -> pd.Timestamp:
    """When a car crossed the line at lap distance line_m, from its lap telemetry (time_s and
    distance_m from the lap start). Integrated distance drifts from the FIA's centreline, so it is
    measured from whichever official line crossing is nearer: the lap start, or the lap end
    (centreline_m - line_m before it)."""
    d, t = tel["distance_m"].to_numpy(dtype=float), tel["time_s"].to_numpy(dtype=float)
    target = line_m if line_m <= centreline_m / 2 else d[-1] - (centreline_m - line_m)
    return start + pd.to_timedelta(float(np.interp(target, d, t)), unit="s")


def line_crossings(laps: pd.DataFrame) -> pd.Series:
    """Each lap's Control Line crossing, rebuilt from exact lap durations. OpenF1 date_start carries
    noise of about 0.06 s (research log 2026-12-08), while lap durations match the official timing to
    the millisecond, so within each run of laps with known durations the crossings are a running sum
    of durations plus one offset per car, fitted as the median over that run's date_starts."""
    laps = laps.sort_values(["driver_number", "lap_number"])
    start = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    out = pd.Series(start.to_numpy(), index=laps.index)
    for _, g in laps.groupby("driver_number"):
        dur = g["lap_duration"].to_numpy(dtype=float)
        num = g["lap_number"].to_numpy()
        run = [0]
        for i in range(1, len(g) + 1):
            if i == len(g) or num[i] != num[i - 1] + 1 or np.isnan(dur[i - 1]):
                idx = g.index[run]
                if len(run) > 1:
                    cum = np.concatenate([[0.0], np.cumsum(dur[run[:-1]])])
                    known = start.loc[idx].notna().to_numpy()
                    base = start.loc[idx][known] - pd.to_timedelta(cum[known], unit="s")
                    if len(base):
                        t0 = base.min() + (base - base.min()).median()
                        out.loc[idx] = (t0 + pd.to_timedelta(cum, unit="s")).to_numpy()
                run = [i]
            else:
                run.append(i)
    return out.reindex(laps.index)


def gaps_ahead(times: pd.Series) -> pd.Series:
    """Seconds since any other car crossed the same line, lapped cars included (B7.2.3 c)."""
    order = times.sort_values()
    gap = order.diff().dt.total_seconds()
    return gap.reindex(times.index)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def straights(distance_m: np.ndarray, speed_kmh: np.ndarray, throttle: np.ndarray, centreline_m: float,
              alt_sectors: list[list[float]], min_m: float = 400.0, full_throttle: float = 98.0,
              ds: float = 5.0) -> pd.DataFrame:
    """Full-throttle runs of min_m or more on a reference lap, in FIA lap distance (the lap's
    integrated distance scaled to the centreline). A run that crosses the Control Line is one
    straight. zone is "alt" when its top-speed point lies in a C5.2.8iii sector (amendment A1)."""
    scale = centreline_m / float(distance_m[-1])
    s = np.arange(0.0, centreline_m, ds)
    v = np.interp(s, distance_m * scale, speed_kmh)
    flat = np.interp(s, distance_m * scale, throttle) >= full_throttle
    runs = _runs(flat)
    n = len(s)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == n:
        runs = [(runs[-1][0], runs[0][1] + n)] + runs[1:-1]
    rows = []
    for a, b in runs:
        idx = np.arange(a, b) % n
        length = (b - a) * ds
        if length < min_m:
            continue
        top = idx[int(np.argmax(v[idx]))]
        rows.append({"start_m": s[idx[0]], "end_m": (s[idx[-1]] + ds) % centreline_m, "length_m": length,
                     "top_m": s[top], "v_entry_kmh": v[idx[0]], "v_top_kmh": v[top],
                     "zone": "alt" if any(lo <= s[top] <= hi for lo, hi in alt_sectors) else "overtake"})
    return pd.DataFrame(rows)


def straight_top_kmh(v0_kmh: float, length_m: float, car: CarParams, mass: float, cda: float,
                     step_m: float = 1.0) -> float:
    """Highest speed a point-mass car reaches running a straight flat out from v0, with energy to spare."""
    v, s, top = v0_kmh / 3.6, 0.0, v0_kmh / 3.6
    while s < length_m:
        p = car.ice_power_w + float(mguk_cap_kmh(v * 3.6, car))
        a = (min(p / v, car.traction_max_n) - 0.5 * car.rho * cda * v * v - car.crr * mass * G) / mass
        v = np.sqrt(max(v * v + 2 * a * step_m, 1.0))
        top, s = max(top, v), s + step_m
    return top * 3.6


def rule_bound_kmh(v0_kmh: float, length_m: float, car: CarParams, cda_scale: float = 1.0) -> float:
    """Top speed with the Overtake curve minus top speed with the standard curve (mid-race fuel)."""
    mass, cda = car.mass_kg + car.fuel_kg / 2, car.cda_straight * cda_scale
    return (straight_top_kmh(v0_kmh, length_m, overtake_car(car), mass, cda)
            - straight_top_kmh(v0_kmh, length_m, car, mass, cda))


def needed_offset_kmh(v_top_kmh: float, length_m: float, gap_s: float = 1.0) -> float:
    """Speed advantage that closes a gap_s deficit over a straight of length_m: v^2 * gap / L."""
    v = v_top_kmh / 3.6
    return v * v * gap_s / length_m * 3.6
