"""Exploratory, A3 development (docs/research_log.md, 2026-12-16): why no alarm level on the grid meets
the false-alarm target on healthy 2026 car-races, and why some races have few or no x. Decides nothing.

    ERSLENS_SOURCE=openf1 python3 scripts/pu_health_a3_explore.py

Reads the same races as development (from data/cache/openf1 after a development run) and writes
results/pu_health_a3/explore/summary.json.
"""
import json
import sys

import numpy as np
import pandas as pd
import pu_health_a3 as a3
import yaml

from erslens import openf1
from erslens import pu_bins as pb

H_SHOWN = (4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0)
REF_RANGE = range(pb.REF_LAPS, 16)
SHUFFLES = 20


def rate(series: list[tuple[np.ndarray, np.ndarray]], sigma: float, h: float, ref: int) -> float:
    k = 0
    for laps, x in series:
        _, flags = pb.cusum(x, sigma, h, ref_laps=ref)
        k += len(pb.episodes(list(np.asarray(laps)[flags])))
    return k / len(series) if series else float("nan")


def smallest_h(series, sigma: float, ref: int) -> float | None:
    for h in pb.H_GRID:
        if rate(series, sigma, h, ref) <= pb.H_TARGET:
            return float(h)
    return None


def shuffled(series, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each car-race's values in a random order: same values, no drift or lap-to-lap dependence."""
    rng = np.random.default_rng(seed)
    return [(laps, rng.permutation(x)) for laps, x in series]


def lag1(series) -> float:
    """Pooled lag-1 autocorrelation of each car-race's values around its own mean."""
    num = den = 0.0
    for _, x in series:
        if len(x) < 3:
            continue
        d = x - x.mean()
        num += float(np.sum(d[:-1] * d[1:]))
        den += float(np.sum(d * d))
    return num / den if den else float("nan")


def level_ratio(series) -> float:
    """Median over car-races of sd(x) / (sd(lap-to-lap change)/sqrt 2): about 1 for independent noise,
    above 1 when the level wanders within the race."""
    r = [np.std(x, ddof=1) / (np.std(np.diff(x), ddof=1) / np.sqrt(2)) for _, x in series if len(x) >= 3]
    return float(np.median(r)) if r else float("nan")


def drift(series, sigma: float, ref: int = pb.REF_LAPS) -> list[float]:
    """Per car-race, the mean of (x - reference)/sigma after the reference laps."""
    out = []
    for _, x in series:
        if len(x) > ref:
            out.append(float(np.mean((x[ref:] - np.median(x[:ref])) / sigma)))
    return out


def study(name: str, series, sigma: float) -> dict:
    counts = [len(x) for _, x in series]
    d = drift(series, sigma)
    real = {ref: [rate(series, sigma, h, ref) for h in H_SHOWN] for ref in REF_RANGE}
    shuf = {ref: [float(np.mean([rate(shuffled(series, s), sigma, h, ref) for s in range(SHUFFLES)]))
                  for h in H_SHOWN] for ref in (pb.REF_LAPS, 10)}
    first = next((ref for ref in REF_RANGE if smallest_h(series, sigma, ref) is not None), None)
    out = {"car_races": len(series), "values_per_car_race_q25_50_75": np.percentile(counts, [25, 50, 75]).tolist(),
           "sigma": sigma, "lag1": lag1(series), "level_ratio": level_ratio(series),
           "drift_q10_50_90": np.percentile(d, [10, 50, 90]).tolist() if d else None,
           "h_shown": list(H_SHOWN), "rate_by_ref": real, "rate_shuffled_by_ref": shuf,
           "smallest_ref_meeting_target": first,
           "h_at_that_ref": smallest_h(series, sigma, first) if first is not None else None}
    print(f"\n{name}: {len(series)} healthy car-races, values per car-race (quartiles) "
          f"{[int(v) for v in out['values_per_car_race_q25_50_75']]}; sigma {sigma:.5f}")
    print(f"  lag-1 autocorrelation {out['lag1']:.2f}; sd(x)/noise scale {out['level_ratio']:.2f} "
          f"(about 0 and 1 if laps were independent)")
    if d:
        print(f"  mean (x - reference)/sigma after the reference, 10th/50th/90th percentile: "
              f"{np.round(out['drift_q10_50_90'], 2).tolist()}")
    print(f"  alarm episodes per healthy car-race at h = {list(H_SHOWN)}")
    for ref in REF_RANGE:
        print(f"    reference {ref:2d} laps: {np.round(real[ref], 3).tolist()}")
    for ref, rates in shuf.items():
        print(f"    reference {ref:2d} laps, values shuffled within each car-race: {np.round(rates, 3).tolist()}")
    print(f"  smallest reference meeting {pb.H_TARGET} at some h on the grid: {first}"
          + (f" (h {out['h_at_that_ref']})" if first is not None else ""))
    return out


def coverage_detail(race: dict) -> dict:
    """Why a race has few x: clear cars per lap, bin times, cells, and the stints that made laps wet."""
    laps = race["laps"]
    clear_per_lap = laps[laps["clear"]].groupby("lap").size()
    cells_per_lap = race["cells"].groupby(["car", "lap"]).size() if len(race["cells"]) else pd.Series(dtype=int)
    stints = openf1.get("stints", ("session_key", race["key"]))
    wet = [{"car": s.get("driver_number"), "compound": s.get("compound"), "lap_start": s.get("lap_start"),
            "lap_end": s.get("lap_end")} for s in stints if str(s.get("compound") or "").upper() in pb.WET]
    out = {"event": race["event"], "laps_with_6_clear_cars": int((clear_per_lap >= pb.MIN_OTHERS + 1).sum()),
           "laps": int(laps["lap"].nunique()),
           "clear_cars_per_lap_median": float(clear_per_lap.median()) if len(clear_per_lap) else 0.0,
           "bin_times": int(len(race["bins"])), "bin_times_by_straight": {
               int(k): int(v) for k, v in race["bins"].groupby("straight").size().items()},
           "cells": int(len(race["cells"])), "car_laps_with_a_cell": int(len(cells_per_lap)),
           "car_laps_with_3_cells": int((cells_per_lap >= pb.MIN_CELLS).sum()), "wet_stints": wet}
    print(f"{race['event']}: laps with at least {pb.MIN_OTHERS + 1} clear cars {out['laps_with_6_clear_cars']} "
          f"of {out['laps']} (median {out['clear_cars_per_lap_median']:.0f} clear cars a lap); bin times "
          f"{out['bin_times']} {out['bin_times_by_straight']}; cells {out['cells']}; car-laps with a cell "
          f"{out['car_laps_with_a_cell']}, with three {out['car_laps_with_3_cells']}")
    for s in wet:
        print(f"  wet-tyre stint: car {s['car']} {s['compound']} laps {s['lap_start']} to {s['lap_end']}")
    return out


def main() -> int:
    cfg = yaml.safe_load((a3.CONFIGS / "pu_health_2026.yaml").read_text())
    incidents = yaml.safe_load((a3.CONFIGS / "pu_incidents_2026.yaml").read_text())["incidents"]
    a2cfg = cfg["a2"]
    gap = float((cfg.get("a3") or {}).get("detection_gap_s", pb.DETECTION_GAP_S))
    races = [a3.load_race(r, cfg["year"], gap) for r in cfg["races"] + a2cfg["test_races"]
             if r["event"] not in a2cfg.get("not_loaded", {})]
    print("\nCoverage detail")
    detail = [coverage_detail(r) for r in races]
    tables = [(r["event"], a3.lap_table(r)) for r in races]
    rows = a3.v1_rows(tables)
    green = sum(int(t["green"].sum()) for _, t in tables)
    dup = sum(int(t.duplicated(["car", "lap"]).sum()) for _, t in tables)
    print(f"\nV1 rows {len(rows)}, green car-laps {green}, duplicated (car, lap) rows {dup}")
    healthy = [(r, sorted(a3.healthy_cars(r, incidents))) for r in races]
    xs = [a3.series(r["x"], "x")[c] for r, cars in healthy for c in cars]
    ys = [a3.series(r["y"], "y")[c] for r, cars in healthy for c in cars if c in set(r["y"]["car"])]
    summary = {"coverage": detail, "v1_rows": len(rows), "green": green, "duplicated_rows": dup,
               "a3": study("A3 (x)", xs, pb.noise_scale([x for _, x in xs])),
               "baseline": study("Lap-time baseline (y)", ys, pb.noise_scale([y for _, y in ys]))}
    a3.write(a3.OUT / "explore" / "summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
