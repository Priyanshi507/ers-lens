"""Diagnose V1 of the Overtake audit (research log 2026-12-08): how precise are OpenF1 lap start times?

Official lap durations are timed to the millisecond, so for each car the next lap's date_start should
be this lap's date_start plus its lap_duration. Prints that residual, and OpenF1 lap durations
against Jolpica lap times, for one race. Reads no speed.

    python scripts/overtake_timing_check.py "Mexico City Grand Prix"
"""
import sys

import pandas as pd

from erslens import openf1
from erslens.ingest import event_info


def residuals(laps: pd.DataFrame) -> pd.Series:
    laps = laps[laps["date_start"].notna()].sort_values(["driver_number", "lap_number"]).copy()
    laps["start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    nxt = laps.groupby("driver_number")[["start", "lap_number"]].shift(-1)
    ok = (nxt["lap_number"] == laps["lap_number"] + 1) & laps["lap_duration"].notna()
    r = (nxt["start"] - laps["start"]).dt.total_seconds() - laps["lap_duration"]
    return r[ok]


def main() -> int:
    event = sys.argv[1]
    date = event_info(2026, event)[1]
    key = openf1.session_key(2026, date, "R")
    laps = openf1.race_laps(key)
    r = residuals(laps)
    print(f"{event}: next date_start - (date_start + lap_duration), {len(r)} laps")
    print(r.describe(percentiles=[.05, .25, .5, .75, .95]).round(3).to_string())
    print("median |residual| s:", round(float(r.abs().median()), 3))
    jol = openf1.jolpica_laps(2026, date)
    both = laps.merge(jol, on=["driver_number", "lap_number"]).dropna(subset=["lap_duration"])
    d = (both["lap_duration"] - both["seconds"]).abs()
    print(f"OpenF1 lap_duration vs Jolpica lap time, {len(d)} laps: median |diff| {d.median():.3f} s, "
          f"95% {d.quantile(.95):.3f} s")
    print("date_start sub-second digits (first 10):", laps["date_start"].dropna().head(10).tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
