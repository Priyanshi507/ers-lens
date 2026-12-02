"""Re-judge the published calls over a grid of clip thresholds and race cut-offs (research log 2026-12-02).

    python scripts/robustness.py

Writes results/robustness/grid.csv and live.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import hindcast_2026

ROOT = Path(__file__).parents[1]
R = ROOT / "results"
OUT = R / "robustness"
THRESHOLDS_KMH = (2.0, 3.0, 4.0, 5.0)
RACE_CUTS = (0.3, 0.4, 0.5, 0.6, 0.7)
LIVE = {"Mexico City Grand Prix": (0.86, R / "oos_real" / "R" / "2026_mexico_city_grand_prix_R_per_lap.csv"),
        "Las Vegas Grand Prix": (24.11, R / "raceweek" / "2026" / "las-vegas" / "real" / "R" /
                                 "2026_las_vegas_grand_prix_R_per_lap.csv")}


def hindcast_laps() -> tuple[pd.DataFrame, pd.DataFrame]:
    h = hindcast_2026.table(R / "fia_fix_calendar_c", R / "multi_rebased_mid/R/race_summary.csv")
    laps = pd.concat([pd.read_csv(f) for f in sorted((R / "multi_rebased_mid" / "R").glob("*_R_per_lap.csv"))])
    laps = laps.assign(event=laps.event.map(lambda e: hindcast_2026.NAMES.get(e, e)))
    return h, laps[laps.event.isin(set(h.event))]


def judge(model_drop: pd.Series, drops_by_race: dict, threshold: float, cut: float) -> pd.DataFrame:
    rows = []
    for event, md in model_drop.items():
        share = float((np.asarray(drops_by_race[event]) >= threshold).mean())
        rows.append({"event": event, "call_clip": md >= threshold, "clipped": share >= cut, "share": share})
    out = pd.DataFrame(rows)
    return out.assign(right=out.call_clip == out.clipped)


def main():
    h, laps = hindcast_laps()
    drops = laps.groupby("event").flat_out_drop_kmh.apply(list).to_dict()
    md = h.set_index("event").model_drop_kmh
    live_md = pd.Series({e: v[0] for e, v in LIVE.items()})
    live_drops = {e: pd.read_csv(f).flat_out_drop_kmh.tolist() for e, (_, f) in LIVE.items()}
    base = judge(md, drops, 3.0, 0.5).set_index("event")
    grid, live = [], []
    for t in THRESHOLDS_KMH:
        for c in RACE_CUTS:
            j = judge(md, drops, t, c).set_index("event")
            k = int(j.clipped.sum())
            grid.append({"threshold_kmh": t, "race_cut": c, "right": int(j.right.sum()), "n": len(j),
                         "majority_right": max(k, len(j) - k), "clipped_races": k,
                         "verdicts_changed": int((j.right != base.right).sum())})
            for e, r in judge(live_md, live_drops, t, c).set_index("event").iterrows():
                live.append({"threshold_kmh": t, "race_cut": c, "event": e, "right": bool(r.right),
                             "share": round(r.share, 3)})
    grid, live = pd.DataFrame(grid), pd.DataFrame(live)
    OUT.mkdir(parents=True, exist_ok=True)
    grid.to_csv(OUT / "grid.csv", index=False)
    live.to_csv(OUT / "live.csv", index=False)
    beat = int((grid.right > grid.majority_right).sum())
    print(grid.pivot(index="threshold_kmh", columns="race_cut", values="right").to_string())
    print(f"R1: call beats the majority call in {beat} of {len(grid)} pairs: {'held' if beat >= 16 else 'not held'}")
    print(f"R2: live verdicts right in {int(live.right.sum())} of {len(live)}: "
          f"{'held' if live.right.all() else 'not held'}")
    return grid, live


if __name__ == "__main__":
    main()
