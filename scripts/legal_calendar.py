"""Findings 8 and 9 on laps that obey every FIA rule in the model, with the corrected solver. LG1-LG5: research log, 2026-12-25.

    python scripts/legal_calendar.py solve "Italian Grand Prix"   # 250 and 350 kW -> results/legal_calendar/
    python scripts/legal_calendar.py judge                        # -> results/legal_calendar/summary.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from atlas import TRACKS, legal, slug  # noqa: E402
from erslens.ingest import load_track  # noqa: E402
from erslens.params import load_car_params  # noqa: E402
from erslens.power_fall import illegal_falls  # noqa: E402
from erslens.track import Track  # noqa: E402
from fia_fix import BOTH_RULES_W, superclip_metrics  # noqa: E402
from hindcast_2026 import table  # noqa: E402
from power_fall import CLIP_KMH, OBSERVED, REAL_CLIP, circuits, rates  # noqa: E402

OUT = ROOT / "results/legal_calendar"
CAR = ROOT / "configs/car_2026.yaml"


def car_under(event: str, cap_w: float):
    from erslens.strategy import race_rules

    # The limit comes last: race_rules sets the race's own.
    return legal(race_rules(load_car_params(CAR), event).with_(superclip_max_w=cap_w), event)


def solve(event: str):
    """Solves the limits that have no lap yet."""
    from erslens.power_fall import lap_ok, solve_restarting

    (OUT / "profiles").mkdir(parents=True, exist_ok=True)
    path = OUT / f"{slug(event)}.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    for cap in BOTH_RULES_W:
        if any(r["cap_kw"] == cap / 1e3 for r in rows):
            continue
        car = car_under(event, cap)
        sol, coarser = solve_restarting(load_track(TRACKS / f"{event}.npz"), car, 0.5 * car.es_capacity_j)
        row = {"event": event, "cap_kw": cap / 1e3, "ok": lap_ok(sol, coarser)}
        if sol is not None:
            o = {k: np.asarray(v) for k, v in sol.out.items()}
            row |= {"lap_s": sol.lap_time_sim_s, **superclip_metrics(o, sol.track.ds, cap)}
            np.savez_compressed(OUT / "profiles" / f"{event}_original_{int(cap / 1e3)}.npz", distance_m=sol.track.distance_m,
                                v_limit=sol.track.v_limit_ms, cmd_w=sol.cmd_w, **{k: o[k] for k in ("v", "deploy", "harvest", "superclip", "dt", "coast", "soc")})
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).sort_values("cap_kw").to_csv(path, index=False)


def judge() -> dict:
    """LG1-LG5 as registered. A circuit with a failed lap counts as a miss."""
    runs = pd.concat(pd.read_csv(OUT / f"{slug(e)}.csv") for e in circuits())
    lap, clip, ok = (runs.pivot_table(index="event", columns="cap_kw", values=k, dropna=False) for k in ("lap_s", "superclip_mj", "ok"))
    both = (ok[250] == 1) & (ok[350] == 1)
    car, broken = load_car_params(CAR), 0
    for r in runs[runs.ok].itertuples():
        z = np.load(OUT / "profiles" / f"{r.event}_original_{int(r.cap_kw)}.npz")
        track = Track(r.event, z["distance_m"], z["v_limit"], np.zeros(len(z["v"]), bool))
        broken += illegal_falls(track, car, z, rates()[r.event] * 1e3, start_cut_w=150e3)["illegal_runs"]
    t = table(OUT, OBSERVED)
    passed = {(r.event, int(r.cap_kw)): bool(r.ok) for r in runs.itertuples()}
    good = np.array([passed[e, c] for e, c in zip(t.event, t.cap_kw)])
    clips = t.clip_share >= REAL_CLIP
    s = {"laps": len(runs), "laps_ok": int(runs.ok.sum()), "illegal_runs": int(broken), "races": len(t),
         "C1": int((both & (clip[350] > clip[250])).sum()), "C3": int((both & (lap[350] - lap[250] <= 0.02)).sum()),
         "calls_right": int((good & ((t.model_drop_kmh >= CLIP_KMH) == clips)).sum()),
         "size_ratio": float((t.model_drop_kmh / t.observed_drop_kmh)[clips & good].median()),
         "spearman": float(t[good].model_drop_kmh.rank().corr(t[good].observed_drop_kmh.rank())),
         "lap_gain_median_s": float((lap[250] - lap[350])[both].median())}
    s |= {"LG1_held": s["laps_ok"] >= 34 and broken == 0, "LG2_held": s["C1"] >= 15, "LG3_held": s["C3"] >= 17,
          "LG4_held": s["calls_right"] >= 13, "LG5_held": s["spearman"] >= 0.6}
    s = {k: bool(v) if isinstance(v, np.bool_) else v for k, v in s.items()}
    t.assign(ok=good).round(3).to_csv(OUT / "drops.csv", index=False)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["solve", "judge"])
    ap.add_argument("event", nargs="?")
    args = ap.parse_args()
    if args.step == "solve":
        solve(args.event)
        return
    s = judge()
    (OUT / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
