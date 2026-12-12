"""Exploratory, after the pilot verdicts: at which step each race's laps were lost before they reached
the detector, and why straight-line bands were refused. Uses the same loading code as the pilot and
the OpenF1 cache; nothing here changes a registered rule."""
import sys
from collections import Counter

import numpy as np
import pandas as pd
import yaml

import pu_health_pilot as pilot
from erslens import openf1
from erslens import pu_health as ph
from erslens.ingest import POS_UNIT_M
from erslens.throttle import full_throttle_mask
from erslens.track import track_from_reference
from derate_analysis import longest_flat_out_run


def band_reason(lap: pd.DataFrame, band, length_m: float) -> tuple[str, float]:
    """The first check in ph.lap_bands that refuses this band on this lap, and for a lift, how far into
    the band the last part-throttle sample is."""
    d = lap["distance_m"].to_numpy(dtype=float)
    d = d * length_m / d[-1]
    v = lap["speed_kmh"].to_numpy(dtype=float)
    flat = full_throttle_mask(lap["throttle"].to_numpy(dtype=float), lap["brake"].to_numpy(dtype=bool))
    inside = (d >= band.start_m) & (d <= band.end_m)
    if inside.sum() < 3:
        return "few_samples", np.nan
    if not (d[0] <= band.start_m and d[-1] >= band.end_m):
        return "lap_cut", np.nan
    if not flat[inside].all():
        return "not_flat", float(d[inside][~flat[inside]].max() - band.start_m)
    if v[inside].max() >= ph.MAX_KMH:
        return "over_290", np.nan
    span = np.flatnonzero(inside)
    if np.diff(d[span[0] - (span[0] > 0): span[-1] + 2]).max() > ph.MAX_GAP_M:
        return "gap", np.nan
    return "ok", np.nan


def race_funnel(race: dict, year: int) -> dict:
    date = pd.Timestamp(race["date"])
    key, key_q = openf1.session_key(year, date, "R"), openf1.session_key(year, date, "Q")
    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    length_m = float(ref["distance_m"].iloc[-1])
    band_table = ph.bands(ref)
    track = track_from_reference(race["event"], ref["distance_m"].to_numpy(), ref["speed_kmh"].to_numpy(),
                                 ref["throttle"].to_numpy(), ds=5.0)
    start_m, end_m = longest_flat_out_run(track, avoid_boundary=True)
    laps = openf1.race_laps(key)
    periods = ph.neutral_periods(openf1.get("race_control", ("session_key", key)),
                                 openf1.lap_windows(laps)["end"].max())
    count = Counter()
    rejects, reasons, lift_m = Counter(), Counter(), []
    cars = {}
    for d in openf1.drivers(key).itertuples():
        car = pilot.load_car(key, int(d.driver_number), d.name_acronym, laps, periods, band_table,
                             length_m, start_m, end_m)
        if not len(car):
            continue
        cars[int(d.driver_number)] = (d.team_name, car)
        once = car.drop_duplicates("lap").set_index("lap")
        usable = pilot.clean(once.reset_index())
        count["laps"] += len(once)
        count["green"] += int(once["green"].sum())
        count["clean"] += int(usable.sum())
        rejects.update(once.loc[once["green"] & once["bad_data"], "reject_reason"].dropna())
        valid = car.pivot(index="lap", columns="band", values="time_s").notna().any(axis=1)
        count["clean_with_a_band"] += int((valid & usable.reindex(valid.index, fill_value=False)).sum())
        s1, _ = ph.car_signals(car, usable)
        count["with_own_reference"] += int((s1.notna().any(axis=1) & usable.reindex(s1.index, fill_value=False)).sum())
        tel = openf1.driver_race(key, d.name_acronym)
        for lap_no, lap in tel.groupby("lap"):
            if lap_no in usable.index and usable[lap_no]:
                for b in band_table.itertuples():
                    why, m = band_reason(lap.reset_index(drop=True), b, length_m)
                    reasons[(b.Index, why)] += 1
                    if why == "not_flat":
                        lift_m.append(m)
    for number, (team, car) in cars.items():
        mates = [n for n, c in cars.items() if c[0] == team and n != number]
        if len(mates) != 1:
            continue
        usable = pilot.clean(car.drop_duplicates("lap"))
        mate_car = cars[mates[0]][1]
        mate = pilot.clean(mate_car.drop_duplicates("lap"))
        s1, s3 = ph.car_signals(car, usable)
        mate_s1, _ = ph.car_signals(mate_car, mate)
        mate_s1 = mate_s1[mate.reindex(mate_s1.index, fill_value=False)]
        sig = ph.pair_signals(s1[usable.reindex(s1.index, fill_value=False)], s3, mate_s1)
        count["detector"] += int(sig["s2"].notna().sum())
    return {"event": race["event"], "bands": band_table.round(0).to_dict("records"), "count": dict(count),
            "rejects": dict(rejects), "reasons": reasons,
            "lift_m": np.percentile(lift_m, [25, 50, 75]).round(0).tolist() if lift_m else []}


def main() -> int:
    cfg = yaml.safe_load(open(pilot.CONFIGS / "pu_health_2026.yaml"))
    steps = ["laps", "green", "clean", "clean_with_a_band", "with_own_reference", "detector"]
    for race in cfg["races"]:
        f = race_funnel(race, cfg["year"])
        print(f"\n{f['event']}: " + " -> ".join(f"{s} {f['count'].get(s, 0)}" for s in steps))
        print(f"  cleaning rejects: {f['rejects']}")
        for i, b in enumerate(f["bands"]):
            why = {w: n for (j, w), n in f["reasons"].items() if j == i}
            print(f"  band {i} {b['start_m']:.0f}-{b['end_m']:.0f} m on clean laps: {why}")
        if f["lift_m"]:
            print(f"  part throttle found up to {f['lift_m']} m into the band (25th, 50th, 75th percentile)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
