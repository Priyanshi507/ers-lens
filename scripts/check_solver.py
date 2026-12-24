"""Does the legal solver pass its own checks? Solves chosen laps and prints only the checks, never which battery steps are visible.

    python scripts/check_solver.py "Belgium|3" "British Grand Prix|0.5"
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import atlas  # noqa: E402
import erslens.power_fall as pf  # noqa: E402
from erslens.ingest import load_track  # noqa: E402
from erslens.params import load_car_params  # noqa: E402
from erslens.strategy import race_rules  # noqa: E402


def main(laps: list[str]) -> int:
    tried, once = Counter(), pf.CompiledLegal.backward

    def counted(self, *args):
        tried[len(self.grid.soc_j)] += 1
        return once(self, *args)

    pf.CompiledLegal.backward = counted
    failed = 0
    for lap in laps:
        event, level = lap.split("|")
        tried.clear()
        t = time.time()
        car = atlas.legal(race_rules(load_car_params(atlas.CAR), event), event)
        sol, coarser = pf.solve_converged(load_track(atlas.TRACKS / f"{event}.npz"), car, float(level) * 1e6)
        ok = pf.lap_ok(sol, coarser)
        failed += not ok
        if sol is None:
            print(f"{event} {level} MJ: no lap found, {dict(tried)} tries, {time.time() - t:.0f} s", flush=True)
            continue
        apart = np.mean(np.abs(sol.out["v"] - coarser.out["v"]) * 3.6 >= pf.TRACE_KMH)
        print(f"{event} {level} MJ: {'ok' if ok else 'NOT ok'}, lap {sol.lap_time_sim_s:.4f} s, coarser {coarser.lap_time_sim_s:.4f} s, "
              f"trace apart {apart:.1%}, end {(sol.soc_end_j - sol.soc0_j) / 1e3:+.1f} kJ, harvest {sol.harvested_j / 1e6:.3f} "
              f"of {sol.car.harvest_per_lap_j / 1e6:g} MJ, {dict(tried)} tries, {time.time() - t:.0f} s", flush=True)
    print(f"{len(laps) - failed} of {len(laps)} laps ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
