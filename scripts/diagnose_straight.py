"""Where does the measured straight end in each race lap, against the reference lap?

Prints, per event, the reference window and the distribution of (end of the race lap's own
flat-out run through the top speed) minus (the reference window's end). Read-only: writes nothing
but a CSV of per-lap values in --out.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from derate_analysis import boundary_offset, longest_flat_out_run, rebase_laps, roll_track  # noqa: E402
from erslens.throttle import full_throttle_mask  # noqa: E402


def own_run_end(lap: pd.DataFrame, lo: float, hi: float) -> tuple[float, float, float]:
    """End of the flat-out run containing the top speed within [lo, hi], that top speed, lap length."""
    win = lap[(lap["distance_m"] >= lo) & (lap["distance_m"] <= hi)]
    if len(win) < 5:
        return np.nan, np.nan, float(lap["distance_m"].max())
    flat = full_throttle_mask(win["throttle"].to_numpy(), win["brake"].astype(bool).to_numpy())
    speed, dist = win["speed_kmh"].to_numpy(), win["distance_m"].to_numpy()
    if not flat.any():
        return np.nan, np.nan, float(lap["distance_m"].max())
    peak = int(np.argmax(np.where(flat, speed, -np.inf)))
    last = peak
    while last + 1 < len(flat) and flat[last + 1]:
        last += 1
    return float(dist[last]), float(speed[peak]), float(lap["distance_m"].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--out", default="results/diagnose_straight")
    args = ap.parse_args()
    from erslens.ingest import load_driver_race, race_drivers, reference_track

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for ev in args.events:
        track = reference_track(args.year, ev)
        offset = boundary_offset(track)
        rolled = roll_track(track, offset)
        start_m, end_m = longest_flat_out_run(rolled, avoid_boundary=True)
        rows = []
        for drv in race_drivers(args.year, ev):
            race = load_driver_race(args.year, ev, drv)
            if race.empty:
                continue
            race = rebase_laps(race, offset)
            for lap_no, lap in race.groupby("lap"):
                e, top, length = own_run_end(lap.reset_index(drop=True), start_m - 500, end_m + 800)
                rows.append({"event": ev, "driver": drv, "lap": lap_no, "run_end_m": e,
                             "minus_ref_end_m": e - end_m, "top_kmh": top, "lap_len_m": length})
        d = pd.DataFrame(rows)
        d.to_csv(out / f"{ev.lower().replace(' ', '_')}.csv", index=False)
        print(f"\n=== {ev} ===")
        print(f"reference lap {track.distance_m[-1]:.0f} m, boundary {offset:.0f} m, window {start_m:.0f}-{end_m:.0f} m "
              f"(checked to {end_m + 100:.0f} m)")
        print(f"race laps: {len(d)}, length m quantiles 5/50/95: "
              f"{d.lap_len_m.quantile([.05, .5, .95]).round(0).tolist()}")
        print(f"own run end minus reference end, m, quantiles 5/25/50/75/95: "
              f"{d.minus_ref_end_m.quantile([.05, .25, .5, .75, .95]).round(0).tolist()}")
        print(f"share of laps whose run ends beyond the checked window (+100 m): {(d.minus_ref_end_m > 100).mean():.2f}")


if __name__ == "__main__":
    main()
