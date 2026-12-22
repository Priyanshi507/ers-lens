"""The observability atlas under the 2027 rules, solved and registered before the 2027 season.

The same circuits, car file, half race fuel and 0.5 MJ steps as scripts/atlas.py, so that only the rules
change: the power unit limits come from configs/car_2027.yaml. 0 to 4.5 MJ is ten levels and nine pairs. The speed-dependent deployment curves of
FIA-F1-DOC-111 are not public, so every circuit is solved for both ends of scripts/forecast_2027.py's family,
and a prediction holds only if it holds at both. Registered in the research log (2026-12-22).

    python scripts/atlas_2027.py levels --curve t280 "Monaco Grand Prix" ...   # ten solves each (GPU)
    python scripts/atlas_2027.py table                                         # atlas_2027.csv, verdicts
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import atlas  # noqa: E402

OUT = atlas.ROOT / "results" / "atlas_2027"
CURVES = ("t280", "none")
SUPERCLIP_W = 375e3                     # C5.2.7, the absolute ERS-K power
LEVELS_J = np.linspace(0.0, 4.5e6, 10)
N_SOC = 361                             # 12.5 kJ a step, as in the 2026 solves, so every level is on the grid
STEP_MJ = 0.5
LOW_PAIRS = (0, 1, 2)                   # below 1.5 MJ
B1_NEEDED, B2_NEEDED = 12, 18
ICE_GAIN = 420.0 / 400.0                # the ratio configs/car_2027.yaml applies for C5.2.3's 5% more fuel flow
RULE_FIELDS = ("mguk_power_w", "deploy_max_w", "es_capacity_j", "superclip_max_w", "harvest_per_lap_j",
               "taper_a1_w", "taper_b1_w_per_kmh", "taper_knee_kmh", "taper_a2_w", "taper_b2_w_per_kmh")


def atlas_car_2027(event: str, curve: str):
    """The 2026 atlas car with the 2027 rules, each event keeping its 2026 race recharge limit."""
    from erslens.params import load_car_params
    from forecast_2027 import car_2027

    base, rules = load_car_params(atlas.CAR), car_2027(event, curve, SUPERCLIP_W)
    return base.with_(ice_power_w=base.ice_power_w * ICE_GAIN, **{f: getattr(rules, f) for f in RULE_FIELDS})


def levels_path(event: str, curve: str) -> Path:
    return OUT / f"{atlas.slug(event)}_{curve}.npz"


def levels(event: str, curve: str) -> None:
    from erslens.ingest import load_track
    from erslens.optimal import dp_car, solve_refined
    from erslens.physics import braking_envelope
    from erslens.strategy import solution_ok

    path = levels_path(event, curve)
    if path.exists():
        print(f"{event} {curve}: done before")
        return
    car = atlas_car_2027(event, curve)
    assert car.es_capacity_j == LEVELS_J[-1], "levels assume the 4.5 MJ window"
    track = load_track(atlas.TRACKS / f"{event}.npz")
    k = int(np.argmin(braking_envelope(track, dp_car(car))))
    speed, charge, lap_s, gap_s, ok = [], [], [], [], []
    for lv in LEVELS_J:
        sol = solve_refined(track, car, soc0_frac=lv / car.es_capacity_j, n_soc=N_SOC)
        speed.append(np.roll(sol.out["v"] * 3.6, k))
        charge.append(np.roll(sol.out["soc"], k))
        lap_s.append(sol.lap_time_sim_s)
        gap_s.append(sol.optimality_gap_s)
        ok.append(solution_ok(sol))
        print(f"{event} {curve}: {lv / 1e6:g} MJ lap {lap_s[-1]:.3f} s, gap {gap_s[-1]:.3f} s, "
              f"{'ok' if ok[-1] else 'NOT ok'}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, distance_m=track.distance_m, length_m=float(track.length_m),
                        speed_kmh=np.array(speed), charge_j=np.array(charge, dtype=np.float32),
                        lap_s=np.array(lap_s), gap_s=np.array(gap_s), ok=np.array(ok))


def blind_mj(shares: np.ndarray) -> float:
    return float((np.asarray(shares) < atlas.MIN_SHARE).sum() * STEP_MJ)


def row(event: str, curve: str) -> dict:
    now = atlas.load_levels(event)
    blind_now = blind_mj(atlas.pair_shares(now["distance_m"], now["speed_kmh"], atlas.DELTA_KMH))
    r = {"circuit": event, "curve": curve, "solved": False, "blind_2026_mj": blind_now}
    path = levels_path(event, curve)
    if not path.exists():
        return r
    z = np.load(path)
    shares = atlas.pair_shares(z["distance_m"], z["speed_kmh"], atlas.DELTA_KMH)
    r.update(solved=bool(z["ok"].all()), blind_2027_mj=blind_mj(shares),
             low_visible=bool((shares[list(LOW_PAIRS)] >= atlas.MIN_SHARE).all()),
             lap_spread_s=round(float(np.ptp(z["lap_s"])), 3))
    r.update({f"pair{i}_share": round(float(s), 4) for i, s in enumerate(shares)})
    return r


def verdicts(rows: list[dict]) -> dict:
    """B1 and B2 as registered: a missing or unsolved circuit counts against both, and both curves must pass."""
    out = {}
    for curve in CURVES:
        good = [r for r in rows if r["curve"] == curve and r["solved"]]
        out[curve] = {"solved": len(good),
                      "B1_blind_wider": sum(r["blind_2027_mj"] > r["blind_2026_mj"] for r in good),
                      "blind_narrower": sum(r["blind_2027_mj"] < r["blind_2026_mj"] for r in good),
                      "B2_low_visible": sum(r["low_visible"] for r in good)}
    out["B1_held"] = all(out[c]["B1_blind_wider"] >= B1_NEEDED for c in CURVES)
    out["B2_held"] = all(out[c]["B2_low_visible"] >= B2_NEEDED for c in CURVES)
    return out


def table() -> int:
    rows = [row(e, c) for c in CURVES for e in atlas.CIRCUITS]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "atlas_2027.csv", index=False)
    summary = verdicts(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["levels", "table"])
    ap.add_argument("events", nargs="*")
    ap.add_argument("--curve", choices=CURVES)
    args = ap.parse_args()
    if args.command == "table":
        return table()
    unknown = [e for e in args.events if e not in atlas.CIRCUITS]
    if unknown or not args.curve:
        ap.error(f"not an atlas circuit: {unknown}" if unknown else "levels needs --curve")
    for event in args.events or atlas.CIRCUITS:
        levels(event, args.curve)
    return 0


if __name__ == "__main__":
    sys.exit(main())
