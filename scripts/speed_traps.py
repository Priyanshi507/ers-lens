"""Each driver's speed-trap readings in qualifying and in the race, for the 16 races of Y1-Y2
(research log 2026-12-02).

    python scripts/speed_traps.py

Needs the network (OpenF1, cached in data/cache/openf1). Writes results/speed/traps_2026.csv.
"""
from pathlib import Path

import pandas as pd

from erslens.openf1 import drivers, get, session_key

ROOT = Path(__file__).parents[1]
SUMMARY = ROOT / "results" / "multi_rebased_mid" / "R" / "race_summary.csv"
OUT = ROOT / "results" / "speed" / "traps_2026.csv"


def readings(key: int, race: bool) -> pd.DataFrame:
    laps = pd.DataFrame(get("laps", ("session_key", key)))
    if race:
        laps = laps[(laps.lap_number > 1) & ~laps.is_pit_out_lap.fillna(False).astype(bool)]
    laps = laps[laps.st_speed.notna()]
    names = drivers(key).set_index("driver_number").name_acronym
    agg = "median" if race else "max"
    out = laps.groupby("driver_number").st_speed.agg([agg, "size"])
    out.index = out.index.map(names)
    return out.set_axis(["trap_kmh", "readings"], axis=1)


def main(year: int = 2026):
    summary = pd.read_csv(SUMMARY)
    rows = []
    for ev in summary[summary.used].itertuples():
        day = pd.Timestamp(ev.date)
        q = readings(session_key(year, day, "Q"), race=False).add_prefix("quali_")
        r = readings(session_key(year, day, "R"), race=True).add_prefix("race_")
        both = q.join(r, how="outer").rename_axis("driver").reset_index()
        rows.append(both.assign(event=ev.event))
        print(f"{ev.event}: {q.quali_trap_kmh.notna().sum()} drivers in qualifying, {r.race_trap_kmh.notna().sum()} in the race")
    out = pd.concat(rows)[["event", "driver", "quali_trap_kmh", "quali_readings", "race_trap_kmh", "race_readings"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} driver-events -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
