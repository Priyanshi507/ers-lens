"""Exploratory, after the pilot verdicts: why the change-point detector stayed silent. Reads only
results/pu_health (written by pu_health_pilot.py); nothing here changes a registered rule."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from erslens import pu_health as ph

OUT = Path(__file__).resolve().parents[1] / "results" / "pu_health"


def main() -> int:
    summary = json.load(open(OUT / "summary.json"))
    problem = summary["ph1"]["problem_laps"]
    mu, kappa, alpha, beta = ph.PRIOR
    print(f"prior predictive scale {np.sqrt(beta * (kappa + 1) / (alpha * kappa)):.3f} s, "
          f"hazard 1/{1 / ph.HAZARD:.0f}, alarm needs P(change in last {ph.RECENT} laps) > {ph.ALARM_P} twice")
    print("green laps rejected by the cleaning:", summary["v1_by_race"])
    rows = []
    for f in sorted(OUT.glob("*_laps.csv")):
        try:
            laps = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            print(f"{f.stem}: no detector laps")
            continue
        for (car, driver), g in laps.groupby(["car", "driver"]):
            g = g.sort_values("lap")
            p = ph.bocpd(g["s2"].to_numpy()) if len(g) else np.zeros(0)
            diffs = np.diff(g["s2"].to_numpy())
            rows.append({"race": f.stem.removesuffix("_laps"), "driver": driver, "incident": g["incident"].iloc[0],
                         "laps": len(g), "first": int(g["lap"].min()), "last": int(g["lap"].max()),
                         "s2_sd": round(float(g["s2"].std()), 3),
                         "lap_to_lap_sd": round(float(np.std(diffs)), 3) if len(diffs) > 1 else np.nan,
                         "max_p": round(float(p[ph.MIN_EARLIER + 1:].max()), 3) if len(p) > ph.MIN_EARLIER + 1 else np.nan,
                         "p_over_half": int((p[ph.MIN_EARLIER + 1:] > ph.ALARM_P).sum())})
            inc = g["incident"].iloc[0]
            if isinstance(inc, str):
                lap = problem.get(inc)
                near = g.assign(p=p.round(3))
                if lap is not None:
                    near = near[near["lap"].between(lap - 6, lap + 2)]
                print(f"\n{inc} ({driver}), problem lap {lap}:")
                print(near[["lap", "s1", "s2", "p"]].to_string(index=False) if len(near) else "  no detector laps near it")
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nper car:")
    print(table.to_string(index=False))
    print("\nmedian over cars:", table[["laps", "s2_sd", "lap_to_lap_sd", "max_p"]].median().round(3).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
