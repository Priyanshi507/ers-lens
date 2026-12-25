"""The six laps no price search had found, with spare charge allowed at the end (research log, 2026-12-25).

    python scripts/missed_laps.py 0      # solves one -> results/missed_laps/0.npz, 0.json
    python scripts/missed_laps.py table  # findings 8, 9 and 14 with them: information, no verdict
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import atlas  # noqa: E402
import legal_calendar as lc  # noqa: E402
from erslens.params import load_car_params  # noqa: E402
from hindcast_2026 import NAMES, drop_from_profile  # noqa: E402

OUT = ROOT / "results/missed_laps"
# circuit, car file, super-clipping limit (kW), charge at the line (MJ)
LAPS = (("Dutch Grand Prix", lc.CAR, 350, 2.0), ("Barcelona Grand Prix", lc.CAR, 250, 2.0), ("Japan", atlas.CAR, 250, 2.5),
        ("Mexico City Grand Prix", atlas.CAR, 350, 0.5), ("Mexico City Grand Prix", atlas.CAR, 350, 2.5), ("Miami", atlas.CAR, 350, 0.5))


def solve(i: int) -> dict:
    from erslens.ingest import load_track
    from erslens.optimal import dp_car
    from erslens.physics import braking_envelope
    from erslens.power_fall import SPARE_GAP_S, STARTS, lap_ok, solve_converged
    from erslens.strategy import race_rules

    event, file, cap, charge = LAPS[i]
    car = atlas.legal(race_rules(load_car_params(file), event).with_(superclip_max_w=cap * 1e3), event)
    track = load_track(atlas.TRACKS / f"{event}.npz")
    for start in STARTS:
        sol, coarser = solve_converged(track, car, charge * 1e6, *start, spare_gap_s=SPARE_GAP_S)
        if lap_ok(sol, coarser):
            break
    row = {"event": event, "car": file.name, "cap_kw": cap, "charge_mj": charge, "ok": lap_ok(sol, coarser)}
    OUT.mkdir(parents=True, exist_ok=True)
    if sol is not None:
        spare = sol.soc_end_j - sol.soc0_j
        o = {k: np.asarray(v) for k, v in sol.out.items()}
        row |= {"lap_s": sol.lap_time_sim_s, "coarser_lap_s": coarser.lap_time_sim_s, "spare_kj": spare / 1e3,
                "at_most_s_from_best": max(0.0, sol.end_price_s_per_j * spare), **lc.superclip_metrics(o, sol.track.ds, cap * 1e3)}
        k = int(np.argmin(braking_envelope(track, dp_car(car))))
        np.savez_compressed(OUT / f"{i}.npz", distance_m=sol.track.distance_m, v_limit=sol.track.v_limit_ms, cmd_w=sol.cmd_w,
                            speed_kmh=np.roll(o["v"] * 3.6, k), half_speed_kmh=np.roll(np.asarray(coarser.out["v"]) * 3.6, k),
                            **{n: o[n] for n in ("v", "deploy", "harvest", "superclip", "dt", "coast", "soc")})
    (OUT / f"{i}.json").write_text(json.dumps(row, indent=1, default=float) + "\n")
    return row


def completed() -> dict:
    """Findings 8, 9 and 14 with the missed laps put in: information, every registered verdict stays."""
    from erslens.power_fall import illegal_falls
    from erslens.track import Track

    rows = [json.loads((OUT / f"{i}.json").read_text()) for i in range(len(LAPS))]
    laps = {i: np.load(OUT / f"{i}.npz") for i, r in enumerate(rows) if r["ok"]}
    illegal = sum(illegal_falls(Track(r["event"], z["distance_m"], z["v_limit"], np.zeros(len(z["v"]), bool)), load_car_params(LAPS[i][1]), z,
                                lc.rates()[r["event"]] * 1e3, start_cut_w=150e3)["illegal_runs"] for i, z in laps.items() for r in [rows[i]])

    runs = pd.concat(pd.read_csv(lc.OUT / f"{lc.slug(e)}.csv") for e in lc.circuits()).set_index(["event", "cap_kw"])
    for i in (0, 1):
        if rows[i]["ok"]:
            runs.loc[(rows[i]["event"], rows[i]["cap_kw"]), ["ok", "lap_s", "superclip_mj"]] = True, rows[i]["lap_s"], rows[i]["superclip_mj"]
    lap, clip, ok = (runs[k].unstack() for k in ("lap_s", "superclip_mj", "ok"))
    both = ok.astype(bool).all(axis=1)

    drops = pd.read_csv(lc.OUT / "drops.csv")
    calls = int((drops.ok & ((drops.model_drop_kmh >= lc.CLIP_KMH) == (drops.clip_share >= lc.REAL_CLIP))).sum())
    dutch = None
    if 0 in laps:
        dutch = drop_from_profile(OUT / "0.npz")
        obs = pd.read_csv(lc.OBSERVED)
        real = obs[obs.event.replace(NAMES) == LAPS[0][0]].iloc[0]
        calls += int((dutch >= lc.CLIP_KMH) == (real["clip_share"] >= lc.REAL_CLIP))

    circuits = []
    for event in atlas.CIRCUITS:
        again = (atlas.RESTARTED_OUT / f"{atlas.slug(event)}_levels.npz").exists()
        lv = atlas.load_levels(event, atlas.RESTARTED_OUT if again else atlas.BALANCED_OUT)
        for i in range(2, 6):
            if LAPS[i][0] == event and rows[i]["ok"]:
                n = int(LAPS[i][3] / 0.5)
                lv["speed_kmh"][n], lv["lap_s"][n], lv["ok"][n] = laps[i]["speed_kmh"], rows[i]["lap_s"], True
        circuits.append(atlas.circuit_row(event, lv))
    solved = [r for r in circuits if r["solved"]]
    seen = [[r[f"pair{i}_share"] >= atlas.MIN_SHARE for i in range(8)] for r in solved]
    return {"laps_found": len(laps), "illegal_runs": int(illegal), "both_limits_solved": int(both.sum()),
            "more_superclipping_under_350": int((clip[350] > clip[250])[both].sum()), "not_slower_under_350": int((lap[350] - lap[250] <= 0.02)[both].sum()),
            "largest_loss_under_350_s": float((lap[350] - lap[250])[both].max()), "dutch_drop_kmh": dutch, "calls_right": calls,
            "map_solved": len(solved), "map_below_1p5_visible": sum(all(s[i] for i in atlas.BELOW_1P5) for s in seen),
            "map_2p5_and_3_told_apart": sum(bool(s[atlas.PAIR_2P5_3]) for s in seen), "map_blind_mj": float(np.mean([8 - r["visible_pairs"] for r in solved]) / 2),
            "map_visible_per_pair": [int(sum(c)) for c in zip(*seen)]}


def main() -> int:
    if sys.argv[1] != "table":
        print(json.dumps(solve(int(sys.argv[1])), default=float))
        return 0
    print(pd.DataFrame([json.loads((OUT / f"{i}.json").read_text()) for i in range(len(LAPS))]).round(4).to_string())
    s = completed()
    (OUT / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
