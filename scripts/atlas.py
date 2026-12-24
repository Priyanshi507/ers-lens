"""Observability atlas: where on each 2026 circuit public speed data could show a car's battery charge.

A charge-neutral lap-time-optimal lap changes with its starting charge only where the battery reaches
empty or full (Gauge fits, research log 2026-12-21). The atlas measures that on every circuit from the
solver alone, before any real data: for each pair of neighbouring charge levels (0, 0.5, ... 4 MJ), the
share of the lap where the two optimal laps' speeds differ by at least DELTA_KMH. Registered in the
research log (2026-12-22, observability atlas) before any atlas solve was run.

    python scripts/atlas.py levels "Monaco Grand Prix" ...   # nine solves per circuit (GPU on Kaggle)
    python scripts/atlas.py table                            # atlas.csv, summary.json, verdicts
    python scripts/atlas.py --legal table                    # the map under C5.12.6-7 and C5.2.7-8 as written, first run:
                                                             # AT1-AT4 (log, 2026-12-23), solved at commit cc3323c
    python scripts/atlas.py --balanced levels                # the same with the corrected solver: BM1-BM4 (log, 2026-12-24)
    python scripts/atlas.py --balanced table
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from erslens import gauge as g  # noqa: E402

OUT = ROOT / "results" / "atlas"
GAUGE = ROOT / "results" / "gauge"
LEGAL_OUT = ROOT / "results" / "atlas_legal"
BALANCED_OUT = ROOT / "results" / "atlas_balanced"
RESTARTED_OUT = ROOT / "results" / "atlas_restarted"   # the circuits of BALANCED_OUT with a failed lap, solved with restarts
BELOW_1P5, PAIR_2P5_3 = (0, 1, 2), 5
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


def legal(car, event: str):
    from erslens.params import electrical_limits

    rate = yaml.safe_load((ROOT / "configs" / "power_fall_2026.yaml").read_text())["kw_per_s"][event]
    return electrical_limits(car).with_(power_fall_w_per_s=rate * 1e3)


def legal_levels(event: str, restarts: bool = False) -> None:
    """The nine levels again with C5.12.6-7 obeyed and C5.2.7-8 as electrical power, each lap on two or three grids."""
    from erslens.ingest import load_track
    from erslens.optimal import dp_car
    from erslens.params import load_car_params
    from erslens.physics import braking_envelope
    from erslens.power_fall import lap_ok, solve_converged, solve_restarting
    from erslens.strategy import race_rules

    path = (RESTARTED_OUT if restarts else BALANCED_OUT) / f"{slug(event)}_levels.npz"
    if path.exists():
        print(f"{event}: uses {path.relative_to(ROOT).as_posix()}")
        return
    car = legal(race_rules(load_car_params(CAR), event), event)
    assert car.es_capacity_j == g.LEVELS_J[-1], "levels assume the 4 MJ window"
    track = load_track(TRACKS / f"{event}.npz")
    k = int(np.argmin(braking_envelope(track, dp_car(car))))
    lost = np.full(len(track.distance_m), np.nan)
    speed, half_speed, lap_s, half_lap_s, ok, prices, last = [], [], [], [], [], [], (0.0, 5e-7)
    for lv in g.LEVELS_J:
        t = time.time()
        sol, half = solve_converged(track, car, lv, *last)
        if restarts and not lap_ok(sol, half):
            sol, half = solve_restarting(track, car, lv)
        ok.append(lap_ok(sol, half))
        speed.append(lost if sol is None else np.roll(sol.out["v"] * 3.6, k))
        half_speed.append(lost if sol is None else np.roll(half.out["v"] * 3.6, k))
        lap_s.append(np.nan if sol is None else sol.lap_time_sim_s)
        half_lap_s.append(np.nan if sol is None else half.lap_time_sim_s)
        last = last if sol is None else (sol.harvest_price_s_per_j, sol.end_price_s_per_j)
        prices.append(last)
        print(f"{event}: {lv / 1e6:g} MJ lap {lap_s[-1]:.3f} s, coarser grid {half_lap_s[-1]:.3f} s, "
              f"{'ok' if ok[-1] else 'NOT ok'}, {time.time() - t:.0f} s", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, distance_m=track.distance_m, length_m=float(track.length_m), speed_kmh=np.array(speed),
             half_speed_kmh=np.array(half_speed), lap_s=np.array(lap_s), half_lap_s=np.array(half_lap_s), ok=np.array(ok),
             harvest_and_end_price_s_per_j=np.array(prices))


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


def load_levels(event: str, legal_out: Path | None = None) -> dict | None:
    """The atlas's own solves, else the Gauge's middle fuel load (the same computation) for its three races."""
    for path in (OUT, GAUGE) if legal_out is None else (legal_out,):
        path = path / f"{slug(event)}_levels.npz"
        if path.exists():
            z = np.load(path)
            return {"distance_m": z["distance_m"], "speed_kmh": z["speed_kmh"], "lap_s": z["lap_s"],
                    "ok": z["ok"], "source": path.relative_to(ROOT).as_posix(),
                    **({} if legal_out is None else {k: z[k] for k in ("half_speed_kmh", "half_lap_s")})}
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


def legal_verdicts(rows: list[dict], n: int = len(CIRCUITS)) -> dict:
    """AT1-AT4 as registered; a circuit missing or not solved counts against every one."""
    solved = [r for r in rows if r["solved"]]
    low = sum(all(r[f"pair{i}_share"] >= MIN_SHARE for i in BELOW_1P5) for r in solved)
    high = sum(r[f"pair{PAIR_2P5_3}_share"] < MIN_SHARE for r in solved)
    middle = sum(r["middle_pair_invisible"] for r in solved)
    blind = sum(8 - r["visible_pairs"] for r in solved) / 2
    return {"circuits": n, "with_results": len(rows), "solved": len(solved), "hidden_mj": blind,
            "largest_grid_difference_s": max((r.get("largest_grid_difference_s", 0.0) for r in rows), default=0.0),
            "pairs_same_on_coarser_grid": sum(r.get("same_on_coarser_grid", 0) for r in rows),
            "AT1_below_1p5_visible": low, "AT2_blind_2p5_to_3": high, "AT3_middle_pair_invisible": middle,
            "AT1_held": low >= 18, "AT2_held": high >= 10, "AT3_held": middle >= 10, "AT4_held": len(solved) >= 19}


def balanced_verdicts(rows: list[dict], first: pd.DataFrame, n: int = len(CIRCUITS)) -> dict:
    """BM1-BM4 as registered on 2026-12-24; a circuit missing or not solved counts against every one."""
    s = legal_verdicts(rows, n)
    pairs = [f"pair{i}_share" for i in range(8)]
    before = first.set_index("circuit")[pairs] >= MIN_SHARE
    same = sum(int((before.loc[r["circuit"]] == [r[p] >= MIN_SHARE for p in pairs]).sum()) for r in rows if r["solved"])
    visible = [sum(r[p] >= MIN_SHARE for r in rows) for p in pairs]
    low, blind = s["AT1_below_1p5_visible"], s["AT2_blind_2p5_to_3"]
    return {**{k: v for k, v in s.items() if not k.startswith("AT")}, "circuits_visible_per_pair": visible,
            "BM1_below_1p5_visible": low, "BM2_blind_2p5_to_3": blind, "BM3_same_as_first_run": same,
            "BM1_held": low >= 18, "BM2_held": len(rows) == n and s["solved"] - blind >= 11,
            "BM3_held": same >= 150, "BM4_held": s["solved"] >= 19}


def table(legal_out: Path | None = None) -> int:
    out = legal_out or OUT
    rows, missing = [], []
    for event in CIRCUITS:
        lv = load_levels(event, legal_out)
        if lv is None:
            missing.append(event)
            continue
        rows.append(circuit_row(event, lv))
        if legal_out:
            half = pair_shares(lv["distance_m"], lv["half_speed_kmh"], DELTA_KMH) >= MIN_SHARE
            full = np.array([rows[-1][f"pair{i}_share"] for i in range(8)]) >= MIN_SHARE
            rows[-1]["same_on_coarser_grid"] = int((half == full).sum())
            rows[-1]["largest_grid_difference_s"] = round(float(np.max(np.abs(lv["lap_s"] - lv["half_lap_s"]))), 4)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "atlas.csv", index=False)
    summary = legal_verdicts(rows) if legal_out else verdicts(rows)
    if legal_out == BALANCED_OUT:
        summary = balanced_verdicts(rows, pd.read_csv(LEGAL_OUT / "atlas.csv"))
    summary["missing"] = missing
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def completed_map() -> dict:
    """The second run with its seven unsolved circuits replaced by the restarted ones: information, no verdict."""
    rows = []
    for event in CIRCUITS:
        again = (RESTARTED_OUT / f"{slug(event)}_levels.npz").exists()
        rows.append(circuit_row(event, load_levels(event, RESTARTED_OUT if again else BALANCED_OUT)))
    pd.DataFrame(rows).to_csv(RESTARTED_OUT / "atlas.csv", index=False)
    solved = [r for r in rows if r["solved"]]
    seen = [[r[f"pair{i}_share"] >= MIN_SHARE for i in range(8)] for r in solved]
    return {"solved": len(solved), "not_solved": [r["circuit"] for r in rows if not r["solved"]],
            "below_1p5_visible": sum(all(s[i] for i in BELOW_1P5) for s in seen),
            "2p5_and_3_told_apart": sum(s[PAIR_2P5_3] for s in seen), "visible_per_pair": [sum(c) for c in zip(*seen)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["levels", "table"])
    ap.add_argument("events", nargs="*")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--legal", action="store_true", help="first run under the rules as written (table only)")
    which.add_argument("--balanced", action="store_true", help="the same rules, each lap ending with its starting charge")
    which.add_argument("--restarted", action="store_true", help="as --balanced, and a failed lap is tried again from other prices")
    args = ap.parse_args()
    if args.command == "levels" and args.legal:
        print("solved once, at commit cc3323c; use --balanced")
        return 2
    if args.command == "levels":
        known = set(yaml.safe_load((ROOT / "configs" / "rules_2026_races.yaml").read_text())["events"])
        for event in args.events or CIRCUITS:
            if event not in known:
                print(f"{event}: no race rules on file")
                return 2
            legal_levels(event, args.restarted) if args.balanced or args.restarted else levels(event)
        return 0
    if args.restarted:
        s = completed_map()
        (RESTARTED_OUT / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
        print(json.dumps(s, indent=1))
        return 0
    return table(LEGAL_OUT if args.legal else BALANCED_OUT if args.balanced else None)


if __name__ == "__main__":
    sys.exit(main())
