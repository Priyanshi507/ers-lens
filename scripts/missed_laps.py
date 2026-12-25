"""The six laps no price search had found, with spare charge allowed at the end (research log, 2026-12-25).

    python scripts/missed_laps.py 0      # solves one -> results/missed_laps/0.npz, 0.json
    python scripts/missed_laps.py table  # all six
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


def main() -> int:
    if sys.argv[1] != "table":
        print(json.dumps(solve(int(sys.argv[1])), default=float))
        return 0
    print(pd.DataFrame([json.loads((OUT / f"{i}.json").read_text()) for i in range(len(LAPS))]).round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
