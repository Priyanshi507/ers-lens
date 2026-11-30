"""Observation, not a test: Qatar and Hungary measured with the seam bridged on both sides
(research log, 2026-11-30). Writes only under results/seam_fix; the hindcast and the race-week
records are not touched. Needs OpenF1 (ERSLENS_SOURCE=openf1) and runs the solver on the CPU.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from derate_analysis import bridge_seam  # noqa: E402
from erslens.ingest import load_track, save_track  # noqa: E402
from hindcast_2026 import BRAKES, drop_from_profile  # noqa: E402

EVENTS = ["Qatar Grand Prix", "Hungarian Grand Prix"]
BEFORE = {"Qatar Grand Prix": ROOT / "results/raceweek/2026/qatar/profiles/Qatar Grand Prix_original_350.npz",
          "Hungarian Grand Prix": ROOT / "results/fia_fix_calendar_c/profiles/Hungarian Grand Prix_original_350.npz"}
OUT = ROOT / "results" / "seam_fix"


def run(*args):
    env = {**os.environ, "PYTHONPATH": "src:scripts", "ERSLENS_SOURCE": "openf1"}
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=env)


def main():
    (OUT / "tracks").mkdir(parents=True, exist_ok=True)
    for ev in EVENTS:
        track, gap = bridge_seam(load_track(ROOT / "results" / "tracks" / f"{ev}.npz"))
        print(f"{ev}: {gap:.0f} m bridged")
        save_track(track, OUT / "tracks" / f"{ev}.npz")
    run("scripts/fia_fix.py", "--tracks", str(OUT / "tracks"), "--cars", "original", "--caps", "350",
        "--out", str(OUT / "model"), "--events", *EVENTS)
    run("scripts/multi_race.py", "--year", "2026", "--events", *EVENTS, "--rebase", "--seam-bridge",
        "--out", str(OUT / "real"))
    real = pd.read_csv(OUT / "real" / "R" / "race_summary.csv").set_index("event")
    old_real = pd.read_csv(ROOT / "results/multi_rebased_mid/R/race_summary.csv").set_index("event")
    rows = []
    for ev in EVENTS:
        after = drop_from_profile(OUT / "model" / "profiles" / f"{ev}_original_350.npz", BRAKES)
        before = drop_from_profile(BEFORE[ev], BRAKES)
        r = real.loc[ev] if ev in real.index else None
        o = old_real.loc[ev] if ev in old_real.index else None
        rows.append({"event": ev, "model_drop_before": round(before, 2), "model_drop_after": round(after, 2),
                     "real_straight_m": None if r is None else r.straight_m,
                     "real_clean_laps": None if r is None else r.clean_laps,
                     "real_clip_share": None if r is None else round(r.clip_share, 3),
                     "real_drop_median": None if r is None else r.drop_kmh_median,
                     "hindcast_clip_share": None if o is None else round(o.clip_share, 3),
                     "hindcast_drop_median": None if o is None else o.drop_kmh_median})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
