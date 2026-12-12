"""Power-unit health monitor pilot: check V1, then predictions PH1-PH3, on the races in
configs/pu_health_2026.yaml, as registered in docs/research_log.md (2026-12-12). Reads OpenF1 and
Jolpica (cached under data/cache/openf1) and results/dataset/laps.csv; writes results/pu_health/.

    ERSLENS_SOURCE=openf1 python scripts/pu_health_pilot.py

Exit code 0 when V1 passes and the predictions were read, 1 when V1 fails (no prediction is read),
2 when a problem lap cannot be found by its registered rule.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from derate_analysis import lap_quality, longest_flat_out_run

from erslens import openf1
from erslens import pu_health as ph
from erslens.ingest import POS_UNIT_M
from erslens.track import track_from_reference

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
OUT = ROOT / "results" / "pu_health"
FINISHED = ("Finished", "Lapped")


class NoProblemLap(Exception):
    pass


def results(year: int, date: pd.Timestamp) -> pd.DataFrame:
    """Jolpica classification: car number, laps completed and status."""
    races = openf1.jolpica(f"{year}.json")["MRData"]["RaceTable"]["Races"]
    match = [r for r in races if abs((pd.Timestamp(r["date"]) - date.normalize()).days) <= 1]
    if len(match) != 1:
        raise LookupError(f"no Jolpica race within a day of {date.date()}")
    res = openf1.jolpica(f"{year}/{match[0]['round']}/results.json?limit=100")["MRData"]["RaceTable"]["Races"][0]
    return pd.DataFrame([{"number": int(r["number"]), "laps": int(r["laps"]), "status": r["status"]}
                         for r in res["Results"]])


def finished(status: str) -> bool:
    return status in FINISHED or status.startswith("+")


def load_car(key: int, number: int, acronym: str, laps: pd.DataFrame, periods: list[dict],
             band_table: pd.DataFrame, length_m: float, start_m: float, end_m: float) -> pd.DataFrame:
    """One row per lap: band times, rpm ratio, and whether the lap is green and clean."""
    tel = openf1.driver_race(key, acronym)
    if tel.empty:
        return pd.DataFrame()
    windows = openf1.lap_windows(laps[laps["driver_number"] == number]).set_index("lap_number")
    windows = windows[~windows.index.duplicated()]
    rows = []
    for lap_no, lap in tel.groupby("lap"):
        lap = lap.reset_index(drop=True)
        w = windows.loc[lap_no] if lap_no in windows.index else None
        neutral = w is None or ph.overlaps(w["start"], w["end"], periods)
        pit = bool(lap["pit_in"].iloc[0] or lap["pit_out"].iloc[0])
        green = lap_no != 1 and not pit and not neutral
        quality, reason = lap_quality(lap, start_m, end_m)
        per_band = ph.lap_bands(lap, band_table, length_m)
        rows += [{"lap": int(lap_no), "band": int(b.band), "time_s": b.time_s, "gear": b.gear, "ratio": b.ratio,
                  "pit": pit, "neutral": neutral, "green": green, "bad_data": quality is None,
                  "reject_reason": None if quality else reason,
                  "start": None if w is None else w["start"], "end": None if w is None else w["end"]}
                 for b in per_band.itertuples()]
    return pd.DataFrame(rows)


def clean(laps_once: pd.DataFrame) -> pd.Series:
    t = laps_once.set_index("lap")
    return t["green"] & ~t["bad_data"]


def problem_lap(rule, number: int, classified: pd.DataFrame, car: pd.DataFrame, periods: list[dict]) -> int:
    if isinstance(rule, int):
        return rule
    if rule == "after_last_classified":
        return int(classified.set_index("number").at[number, "laps"]) + 1
    if rule == "before_safety_car":
        sc = [p for p in periods if p["kind"] == "SC"]
        if len(sc) > 1:
            pits = car[car["pit"]].drop_duplicates("lap")
            under_vsc = [v for v in periods if v["kind"] == "VSC"
                         and any(ph.overlaps(r.start, r.end, [v]) for r in pits.itertuples())]
            sc = [p for p in sc if under_vsc and p["start"] > under_vsc[0]["start"]][:1]
        if len(sc) != 1:
            raise NoProblemLap(f"car {number}: {len(sc)} Safety Car periods fit the rule")
        laps = car.drop_duplicates("lap")
        before = laps[pd.to_datetime(laps["end"], utc=True) <= sc[0]["start"]]["lap"]
        if before.empty:
            raise NoProblemLap(f"car {number}: no lap ends before the Safety Car")
        print(f"  car {number}: Safety Car from {sc[0]['start']}, problem laps {before.iloc[-2:].tolist()}")
        return int(before.iloc[-1])
    raise ValueError(rule)


def run_race(race: dict, year: int, incidents: list[dict], rules: dict, dataset: pd.DataFrame) -> dict:
    date = pd.Timestamp(race["date"])
    key, key_q = openf1.session_key(year, date, "R"), openf1.session_key(year, date, "Q")
    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    length_m = float(ref["distance_m"].iloc[-1])
    band_table = ph.bands(ref)
    track = track_from_reference(race["event"], ref["distance_m"].to_numpy(), ref["speed_kmh"].to_numpy(),
                                 ref["throttle"].to_numpy(), ds=5.0)
    start_m, end_m = longest_flat_out_run(track, avoid_boundary=True)
    laps = openf1.race_laps(key)
    ends = openf1.lap_windows(laps)["end"]
    periods = ph.neutral_periods(openf1.get("race_control", ("session_key", key)), ends.max())
    drivers = openf1.drivers(key)
    classified = results(year, date)
    print(f"{race['event']}: {len(band_table)} bands, longest straight {start_m:.0f}-{end_m:.0f} m, "
          + ", ".join(f"{p['kind']} {p['start']:%H:%M:%S}-{p['end']:%H:%M:%S}" for p in periods))
    cars = {}
    for d in drivers.itertuples():
        car = load_car(key, int(d.driver_number), d.name_acronym, laps, periods, band_table, length_m, start_m, end_m)
        if len(car):
            cars[int(d.driver_number)] = (d.name_acronym, d.team_name, car)
    incident_here = {int(i["seat"].split("/")[1]): i for i in incidents if i["event"] == race["event"]}
    status = classified.set_index("number")["status"]
    out = {"event": race["event"], "role": race["role"], "v1_rows": [], "cars": [], "problem_laps": {}}
    for number, (acronym, team, car) in cars.items():
        laps_once = car.drop_duplicates("lap")
        out["v1_rows"] += [{"car": number, "lap": r.lap, "rejected": r.bad_data}
                           for r in laps_once[laps_once["green"]].itertuples()]
        mates = [n for n, c in cars.items() if c[1] == team and n != number]
        usable = clean(laps_once)
        s1, s3 = ph.car_signals(car, usable)
        if len(mates) != 1:
            print(f"  car {number} {acronym}: {len(mates)} teammates found, not monitored")
            continue
        mate = clean(cars[mates[0]][2].drop_duplicates("lap"))
        mate_s1, _ = ph.car_signals(cars[mates[0]][2], mate)
        mate_s1 = mate_s1[mate.reindex(mate_s1.index, fill_value=False)]
        sig = ph.pair_signals(s1[usable.reindex(s1.index, fill_value=False)], s3, mate_s1)
        sig = sig[sig["s2"].notna()]
        flags = ph.alarms(sig["s2"].to_numpy()) if len(sig) else np.zeros(0, bool)
        forest = ph.forest_flags(sig[["s1", "s2", "s3"]].to_numpy(), seed=number) if len(sig) else flags
        inc = incident_here.get(number)
        healthy = inc is None and number in status.index and finished(status[number])
        out["cars"].append({"number": number, "driver": acronym, "team": team, "mate": mates[0],
                            "incident": None if inc is None else inc["id"], "healthy": healthy,
                            "status": status.get(number), "laps": sig.index.tolist(),
                            "s1": sig["s1"].round(4).tolist(), "s2": sig["s2"].round(4).tolist(),
                            "s3": sig["s3"].round(5).tolist(), "alarm": flags.tolist(), "forest": forest.tolist(),
                            "alarm_laps": sig.index[flags].tolist(),
                            "episodes": [[int(sig.index[a]), int(sig.index[b])] for a, b in ph.episodes(flags)],
                            "rejected": laps_once[laps_once["bad_data"]]["reject_reason"].value_counts().to_dict()})
        if inc is not None and inc["id"] in rules:
            out["problem_laps"][inc["id"]] = problem_lap(rules[inc["id"]], number, classified, car, periods)
    rows = dataset[pd.to_datetime(dataset["date"]) == date.normalize()]
    clip = rows.set_index(["driver", "lap"])["clips"]
    ph3_rows = []
    for c in out["cars"]:
        if not c["healthy"]:
            continue
        mate = cars[c["mate"]][0]
        for lap, alarm in zip(c["laps"], c["alarm"]):
            if (c["driver"], lap) in clip.index and (mate, lap) in clip.index:
                ph3_rows.append({"both_clip": bool(clip[(c["driver"], lap)] and clip[(mate, lap)]), "alarm": alarm})
    out["ph3_rows"] = ph3_rows
    return out


def main() -> int:
    cfg = yaml.safe_load(open(CONFIGS / "pu_health_2026.yaml"))
    incidents = yaml.safe_load(open(CONFIGS / "pu_incidents_2026.yaml"))["incidents"]
    dataset = pd.read_csv(ROOT / "results" / "dataset" / "laps.csv")
    try:
        races = [run_race(r, cfg["year"], incidents, cfg["problem_lap"], dataset) for r in cfg["races"]]
    except NoProblemLap as e:
        print(f"Stopped: {e}. A dated amendment must fix the problem lap before any verdict.")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    v1_rows = pd.DataFrame([dict(r, race=x["event"]) for x in races for r in x["v1_rows"]])
    v1_rows["car"] = v1_rows["race"] + "/" + v1_rows["car"].astype(str)
    v1 = ph.v1(v1_rows)
    rejects = {race: {"rejected": int(g["rejected"].sum()), "green_laps": len(g)} for race, g in v1_rows.groupby("race")}
    print(f"V1: last five laps rejected {v1['late_rate']:.3f} of {v1['late_laps']}, other laps "
          f"{v1['other_rate']:.3f} of {v1['other_laps']}: {'pass' if v1['pass'] else 'FAIL'}")
    summary = {"v1": v1, "v1_by_race": rejects}
    if not v1["pass"]:
        json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=str)
        print("V1 failed: the cleaning is amended first; no prediction is read.")
        return 1
    alarm_laps = {c["incident"]: c["alarm_laps"] for x in races for c in x["cars"] if c["incident"]}
    pilot_events = {r["event"] for r in cfg["races"]}
    grade_a = {i["id"] for i in incidents if i["grade"] == "A" and i["in_race"] and i["event"] in pilot_events}
    found = {k: v for x in races for k, v in x["problem_laps"].items()}
    problem = {k: found.get(k) for k in sorted(grade_a)}
    summary["ph1"] = ph.ph1(alarm_laps, problem)
    summary["ph1"]["problem_laps"] = problem
    summary["ph2"] = ph.ph2({x["event"]: sum(len(c["episodes"]) for c in x["cars"] if c["healthy"]) for x in races})
    summary["ph3"] = ph.ph3(pd.DataFrame([r for x in races for r in x["ph3_rows"]], columns=["both_clip", "alarm"]))
    summary["reported"] = {
        "incident_cars": {c["incident"]: {"alarm_laps": c["alarm_laps"],
                                          "forest_laps": [lap for lap, f in zip(c["laps"], c["forest"]) if f]}
                          for x in races for c in x["cars"] if c["incident"]},
        "healthy_alarms": {x["event"]: {c["driver"]: c["episodes"] for c in x["cars"] if c["healthy"] and c["episodes"]}
                           for x in races},
        "healthy_alarm_rate_per_car": float(np.mean([len(c["episodes"]) for x in races for c in x["cars"]
                                                     if c["healthy"]])),
        "forest_alarms_healthy": int(sum(sum(c["forest"]) for x in races for c in x["cars"] if c["healthy"])),
    }
    for x in races:
        pd.DataFrame([{"car": c["number"], "driver": c["driver"], "lap": lap, "s1": a, "s2": b, "s3": s3,
                       "alarm": al, "forest": f, "healthy": c["healthy"], "incident": c["incident"]}
                      for c in x["cars"] for lap, a, b, s3, al, f in
                      zip(c["laps"], c["s1"], c["s2"], c["s3"], c["alarm"], c["forest"])]
                     ).to_csv(OUT / f"{x['event'].lower().replace(' ', '_')}_laps.csv", index=False)
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=str)
    p1, p2, p3 = summary["ph1"], summary["ph2"], summary["ph3"]
    print(f"PH1: {sum(p1['hits'].values())} of {len(p1['hits'])} flagged within 3 laps "
          f"{p1['hits']}: {'pass' if p1['pass'] else 'FAIL'}")
    print(f"PH2: alarm episodes on cars with no reported problem {p2['per_race']}: "
          f"{'pass' if p2['pass'] else 'FAIL'}")
    print(f"PH3: alarm rate {p3['clip_rate']:.3f} on {p3['clip_laps']} laps where both teammates clip, "
          f"{p3['other_rate']:.3f} on {p3['other_laps']} other laps: {'pass' if p3['pass'] else 'FAIL'}")
    print(f"Reported only: {json.dumps(summary['reported'], default=str)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
