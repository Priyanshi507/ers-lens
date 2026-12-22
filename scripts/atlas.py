"""Observability atlas: where on each 2026 circuit public speed data could show a car's battery charge.

A charge-neutral lap-time-optimal lap changes with its starting charge only where the battery reaches
empty or full (Gauge fits, research log 2026-12-21). The atlas measures that on every circuit from the
solver alone, before any real data: for each pair of neighbouring charge levels (0, 0.5, ... 4 MJ), the
share of the lap where the two optimal laps' speeds differ by at least DELTA_KMH. Registered in the
research log (2026-12-22, observability atlas) before any atlas solve was run.

    python scripts/atlas.py levels "Monaco Grand Prix" ...   # nine solves per circuit (GPU on Kaggle)
    python scripts/atlas.py table                            # atlas.csv, summary.json, verdicts
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from erslens import gauge as g  # noqa: E402

OUT = ROOT / "results" / "atlas"
GAUGE = ROOT / "results" / "gauge"
TRACKS = ROOT / "results" / "tracks"
CAR = ROOT / "configs" / "car_2026_q_low.yaml"
# Circuits whose saved track is within check_tracks.py's bounds of the FIA centreline length (2026-12-20).
# Bahrain (held at Sepang) and the Netherlands have no centreline length on file, so they are not checked.
CIRCUITS = ["Abu Dhabi Grand Prix", "Australia", "Austria", "Azerbaijan Grand Prix", "Barcelona Grand Prix",
            "Belgium", "British Grand Prix", "Canada", "China", "Hungarian Grand Prix", "Italian Grand Prix",
            "Japan", "Las Vegas Grand Prix", "Mexico City Grand Prix", "Miami", "Monaco Grand Prix",
            "Qatar Grand Prix", "Singapore Grand Prix", "Spanish Grand Prix", "United States Grand Prix"]
DELTA_KMH = 2.0             # OpenF1 speed is whole km/h; one unit either way
SENSITIVITY_KMH = (1.0, 4.0)
MIN_SHARE = 0.05            # a pair is visible where at least 5% of the lap differs by DELTA_KMH
ENDS, MIDDLE = (0, 7), (2, 3, 4, 5)   # pairs: 0 is 0-0.5 MJ, 7 is 3.5-4 MJ; middle covers 1-3 MJ


def slug(event: str) -> str:
    return event.lower().replace(" ", "_")


def levels(event: str) -> None:
    """The nine charge levels' optimal laps at half race fuel, as gauge.py levels computes its middle load."""
    from erslens.ingest import load_track
    from erslens.optimal import dp_car, solve_refined
    from erslens.params import load_car_params
    from erslens.physics import braking_envelope
    from erslens.strategy import race_rules, solution_ok

    path = OUT / f"{slug(event)}_levels.npz"
    for done in (path, GAUGE / f"{slug(event)}_levels.npz"):
        if done.exists():
            print(f"{event}: uses {done.relative_to(ROOT).as_posix()}")
            return
    car = race_rules(load_car_params(CAR), event)
    assert car.es_capacity_j == g.LEVELS_J[-1], "levels assume the 4 MJ window"
    track = load_track(TRACKS / f"{event}.npz")
    k = int(np.argmin(braking_envelope(track, dp_car(car))))
    speed, lap_s, gap_s, ok = [], [], [], []
    for lv in g.LEVELS_J:
        sol = solve_refined(track, car, soc0_frac=lv / car.es_capacity_j)
        speed.append(np.roll(sol.out["v"] * 3.6, k))
        lap_s.append(sol.lap_time_sim_s)
        gap_s.append(sol.optimality_gap_s)
        ok.append(solution_ok(sol))
        print(f"{event}: {lv / 1e6:g} MJ lap {lap_s[-1]:.3f} s, gap {gap_s[-1]:.3f} s, "
              f"{'ok' if ok[-1] else 'NOT ok'}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, distance_m=track.distance_m, length_m=float(track.length_m), speed_kmh=np.array(speed),
             lap_s=np.array(lap_s), gap_s=np.array(gap_s), ok=np.array(ok))


def load_levels(event: str) -> dict | None:
    """The atlas's own solves, else the Gauge's middle fuel load (the same computation) for its three races."""
    for path in (OUT / f"{slug(event)}_levels.npz", GAUGE / f"{slug(event)}_levels.npz"):
        if path.exists():
            z = np.load(path)
            return {"distance_m": z["distance_m"], "speed_kmh": z["speed_kmh"], "lap_s": z["lap_s"],
                    "ok": z["ok"], "source": path.relative_to(ROOT).as_posix()}
    return None


def distance_weights(distance_m: np.ndarray) -> np.ndarray:
    """Each sample's share of the lap: half the gap to each neighbour."""
    d = np.asarray(distance_m, dtype=float)
    gaps = np.diff(d)
    w = np.zeros_like(d)
    w[:-1] += gaps / 2
    w[1:] += gaps / 2
    return w / w.sum()


def pair_shares(distance_m: np.ndarray, speed_kmh: np.ndarray, delta_kmh: float) -> np.ndarray:
    """For each neighbouring pair of levels, the share of the lap where their speeds differ by >= delta."""
    w = distance_weights(distance_m)
    diff = np.abs(np.diff(np.asarray(speed_kmh, dtype=float), axis=0))
    return (diff >= delta_kmh) @ w


def circuit_row(event: str, lv: dict) -> dict:
    row = {"circuit": event, "source": lv["source"], "solved": bool(np.all(lv["ok"]))}
    shares = pair_shares(lv["distance_m"], lv["speed_kmh"], DELTA_KMH)
    for i, s in enumerate(shares):
        row[f"pair{i}_share"] = round(float(s), 4)
    visible = shares >= MIN_SHARE
    row["visible_pairs"] = int(visible.sum())
    row["ends_share"] = float(shares[list(ENDS)].mean())
    row["middle_share"] = float(shares[list(MIDDLE)].mean())
    row["ends_above_middle"] = row["solved"] and row["ends_share"] > row["middle_share"]
    row["middle_pair_invisible"] = row["solved"] and bool((~visible[list(MIDDLE)]).any())
    for d in SENSITIVITY_KMH:
        row[f"visible_pairs_{d:g}kmh"] = int((pair_shares(lv["distance_m"], lv["speed_kmh"], d) >= MIN_SHARE).sum())
    lap = np.asarray(lv["lap_s"], dtype=float)
    row["lap_spread_s"] = round(float(lap.max() - lap.min()), 3)
    return row


def verdicts(rows: list[dict], n: int = len(CIRCUITS)) -> dict:
    """P1 and P2 as registered; a circuit missing or not solved counts against both."""
    p1 = sum(r["ends_above_middle"] for r in rows)
    p2 = sum(r["middle_pair_invisible"] for r in rows)
    return {"circuits": n, "with_results": len(rows), "solved": sum(r["solved"] for r in rows),
            "P1_ends_above_middle": p1, "P1_held": p1 >= 16,
            "P2_middle_pair_invisible": p2, "P2_held": p2 >= 10}


def table() -> int:
    rows, missing = [], []
    for event in CIRCUITS:
        lv = load_levels(event)
        if lv is None:
            missing.append(event)
            continue
        rows.append(circuit_row(event, lv))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "atlas.csv", index=False)
    summary = verdicts(rows)
    summary["missing"] = missing
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["levels", "table"])
    ap.add_argument("events", nargs="*")
    args = ap.parse_args()
    if args.command == "levels":
        known = set(yaml.safe_load((ROOT / "configs" / "rules_2026_races.yaml").read_text())["events"])
        for event in args.events or CIRCUITS:
            if event not in known:
                print(f"{event}: no race rules on file")
                return 2
            levels(event)
        return 0
    return table()


if __name__ == "__main__":
    sys.exit(main())
