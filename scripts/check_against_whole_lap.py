"""Checks laps of the main solver against an independent method (src/erslens/whole_lap.py).

    pip install casadi
    python scripts/check_against_whole_lap.py "Barcelona Grand Prix" "Austria" "Dutch Grand Prix"

For each circuit (250 kW super-clipping, 2 MJ, no price on harvest, the power-cut rule off, as in finding 9) it solves the lap
with the main solver, improves it without a grid, and replays the improved commands in the simulator. The replay is the number to trust.
"""
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import erslens.optimal as opt  # noqa: E402
from erslens.ingest import load_track  # noqa: E402
from erslens.params import load_car_params  # noqa: E402
from erslens.strategy import race_rules  # noqa: E402
from erslens.whole_lap import improve  # noqa: E402

SOC0_J = 2e6


def main(events: list[str]) -> int:
    rows = []
    for event in events:
        car = opt.dp_car(race_rules(load_car_params(ROOT / "configs" / "car_2026.yaml"), event).with_(superclip_max_w=250e3))
        track = opt.start_at_slowest_point(load_track(ROOT / "results" / "tracks" / f"{event}.npz"), car)
        for penalty in (1e-3, 1e-6):   # the published finish penalty and the gentler one
            opt.MISS_PENALTY_S_PER_J = penalty   # read when the solver is compiled
            c = opt._Compiled(track, car, opt.grid_with(car, 0.125, 321), True)
            sol, _ = opt._attempt(c, car, track, SOC0_J, 0.0)
            lap = improve(track, car, sol.out, SOC0_J)
            out = {k: np.asarray(a) for k, a in c.replay(jnp.asarray(lap["cmd_w"]), SOC0_J).items()}
            rows.append({"event": event, "finish_penalty": penalty, "main_s": round(sol.lap_time_sim_s, 4),
                         "main_spare_kj": round((sol.soc_end_j - SOC0_J) / 1e3, 1), "whole_lap_s": round(lap["lap_s"], 4),
                         "converged": lap["converged"], "replayed_s": round(float(out["dt"].sum()), 4),
                         "replayed_spare_kj": round(float(out["soc"][-1] - SOC0_J) / 1e3, 1)})
            print(json.dumps(rows[-1]), flush=True)
    path = ROOT / "results" / "whole_lap_check.json"
    path.write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
