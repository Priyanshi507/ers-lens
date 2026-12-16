"""Power-unit health monitor, design A3 (docs/research_log.md, 2026-12-15): acceleration per speed bin
against the field on laps clear of Overtake, monitored with a one-sided CUSUM.

    ERSLENS_SOURCE=openf1 python scripts/pu_health_a3.py                  development, the 2026 races
    ERSLENS_SOURCE=openf1 python scripts/pu_health_a3.py --race EVENT     one 2027 race, after its labels
    ERSLENS_SOURCE=openf1 python scripts/pu_health_a3.py --season         checks and predictions, 2027

Development reports coverage, the noise scale, the false-alarm rate at every h and the chosen h, for A3
and for the lap-time baseline, and the traces of the 2026 incident windows. A 2027 run refuses to start,
before it reads anything, until docs/research_log.md has a dated entry whose heading says "A3 values
frozen", configs/pu_health_2026.yaml has every a3 value, and configs/pu_incidents_2027.yaml records that
the race's labels were searched. Writes results/pu_health_a3/.

Exit codes: 0 done; 1 V1 or C1 failed on the 2027 races, so no prediction is read; 2 a 2027 race has no
output yet; 3 the run was refused.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pu_health_a2 as a2
import yaml

from erslens import openf1
from erslens import overtake as ov
from erslens import pu_bins as pb
from erslens import pu_gates as pg
from erslens import pu_health as ph
from erslens.ingest import POS_UNIT_M

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
LOG = ROOT / "docs" / "research_log.md"
OUT = ROOT / "results" / "pu_health_a3"
FROZEN = re.compile(r"^## \d{4}-\d{2}-\d{2}.*: .*A3 values frozen", re.MULTILINE)
FROZEN_VALUES = ("sigma", "h", "baseline_sigma", "baseline_h", "c1_share")


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str))


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def slug(event: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", event.lower()).strip("_")


def refused(cfg: dict, log: Path | None = None) -> str | None:
    """Why a 2027 run may not start yet, or None."""
    if not FROZEN.search((log or LOG).read_text()):
        return "the research log has no dated entry whose heading says 'A3 values frozen'"
    a3 = cfg.get("a3") or {}
    for name in FROZEN_VALUES:
        v = a3.get(name)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
            return f"configs/pu_health_2026.yaml has no positive a3.{name}"
    return None


def load_race(race: dict, year: int, detection_gap: float) -> dict:
    """Every car-lap with green and clear flags and lap time, A3's x and the baseline's y."""
    date = pd.Timestamp(race["date"])
    key, key_q = openf1.session_key(year, date, "R"), openf1.session_key(year, date, "Q")
    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    length_m = float(ref["distance_m"].iloc[-1])
    table = pg.straights(ref)
    edges = pb.bins()
    laps = openf1.race_laps(key)
    messages = openf1.get("race_control", ("session_key", key))
    windows = pd.concat([openf1.lap_windows(g) for _, g in laps.groupby("driver_number")], ignore_index=True)
    windows = windows.rename(columns={"driver_number": "car", "lap_number": "lap"}).astype({"car": int, "lap": int})
    windows = windows.drop_duplicates(["car", "lap"])
    end = windows["end"].max()
    periods = ph.neutral_periods(messages, end)
    low_grip, low_grip_text = pb.low_grip_periods(messages, end)
    enabled = ov.enabled_intervals(messages, end)
    tel, names = {}, {}
    for d in openf1.drivers(key).itertuples():
        t = openf1.driver_race(key, d.name_acronym)
        if not t.empty:
            tel[int(d.driver_number)], names[int(d.driver_number)] = t, d.name_acronym
    compounds = [t[["lap", "compound"]].drop_duplicates("lap") for t in tel.values()]
    wet = pb.wet_laps(pd.concat(compounds, ignore_index=True)) if compounds else set()
    clear = pb.clear_laps(pb.crossings(laps), windows, enabled, detection_gap)
    span = windows.set_index(["car", "lap"])
    lap_rows, bin_rows = [], []
    for number, t in tel.items():
        for lap_no, lap in t.groupby("lap"):
            lap, lap_no = lap.reset_index(drop=True), int(lap_no)
            w = span.loc[(number, lap_no)] if (number, lap_no) in span.index else None
            neutral = w is None or ph.overlaps(w["start"], w["end"], periods)
            grip = w is not None and pb.in_periods(w["start"], w["end"], low_grip)
            pit = bool(lap["pit_in"].iloc[0] or lap["pit_out"].iloc[0])
            green = lap_no != 1 and not pit and not neutral and not grip and lap_no not in wet
            is_clear = green and (number, lap_no) in clear
            lap_rows.append({"car": number, "lap": lap_no, "green": green, "clear": is_clear, "pit": pit,
                             "start": None if w is None else w["start"], "end": None if w is None else w["end"],
                             "lap_s": np.nan if w is None else w["lap_duration"]})
            if is_clear:
                arrays = pg.lap_arrays(lap, length_m)
                bin_rows += [{"car": number, "lap": lap_no, **b}
                             for b in pb.bin_times(arrays, pg.runs(arrays, table), table, edges)]
    lap_df = pd.DataFrame(lap_rows)
    bin_df = pd.DataFrame(bin_rows, columns=["car", "lap", "straight", "bin", "time_s"])
    cell_rows = pb.cells(bin_df)
    x = pb.lap_x(cell_rows)
    y = pb.lap_time_y(lap_df[lap_df["clear"]][["car", "lap", "lap_s"]])
    green, n_clear = int(lap_df["green"].sum()), int(lap_df["clear"].sum())
    print(f"{race['event']}: {len(table)} straights; green car-laps {green}, clear {n_clear}, "
          f"with x {len(x)} ({len(x) / green if green else 0:.0%}); wet laps {sorted(wet) or 'none'}")
    for text in low_grip_text:
        print(f"  race control, low grip: {text}")
    return {"event": race["event"], "date": date, "periods": periods, "names": names,
            "classified": a2.pilot.results(year, date), "laps": lap_df, "x": x, "y": y,
            "bins": bin_df, "cells": cell_rows, "key": key, "low_grip_messages": low_grip_text,
            "wet_laps": sorted(wet)}


def series(frame: pd.DataFrame, col: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    return {int(car): (g["lap"].to_numpy(dtype=int), g[col].to_numpy(dtype=float))
            for car, g in frame.sort_values("lap").groupby("car")}


def healthy_cars(race: dict, incidents: list[dict]) -> set[int]:
    """Classified finishers with no incident of any grade listed for this race and at least
    pb.HEALTHY_MIN_X laps with an x."""
    listed = {int(i["seat"].split("/")[1]) for i in incidents if i["event"] == race["event"]}
    status = race["classified"].set_index("number")["status"]
    counts = race["x"].groupby("car").size()
    return {int(c) for c, n in counts.items() if n >= pb.HEALTHY_MIN_X and c not in listed
            and c in status.index and a2.pilot.finished(status[c])}


def monitor(race: dict, sigma: float, h: float, sigma_y: float, h_y: float, incidents: list[dict]) -> list[dict]:
    healthy = healthy_cars(race, incidents)
    here = {int(i["seat"].split("/")[1]): i["id"] for i in incidents if i["event"] == race["event"]}
    xs, ys = series(race["x"], "x"), series(race["y"], "y")
    cars = []
    for number in sorted(set(race["laps"]["car"])):
        laps, x = xs.get(number, (np.array([], int), np.array([])))
        s, flags = pb.cusum(x, sigma, h)
        laps_y, y = ys.get(number, (np.array([], int), np.array([])))
        _, flags_y = pb.cusum(y, sigma_y, h_y)
        alarm = [int(v) for v in laps[flags]]
        alarm_y = [int(v) for v in laps_y[flags_y]]
        cars.append({"number": int(number), "driver": race["names"].get(number), "incident": here.get(number),
                     "healthy": number in healthy, "laps": laps.tolist(), "x": np.round(x, 5).tolist(),
                     "S": [None if np.isnan(v) else round(float(v), 3) for v in s],
                     "alarm_laps": alarm, "episodes": pb.episodes(alarm),
                     "baseline_alarm_laps": alarm_y, "baseline_episodes": pb.episodes(alarm_y)})
    return cars


def incident_windows(race: dict, incidents: list[dict], rules: dict, cars: list[dict]) -> dict:
    """Per incident of this race with a problem-lap rule: problem lap, laps completed, whether its window
    is ready, and the car's alarms."""
    problem = a2.problem_laps(race, incidents, rules)
    done = race["classified"].set_index("number")["laps"]
    by_car = {c["number"]: c for c in cars}
    out = {}
    for inc in incidents:
        if inc["id"] not in problem:
            continue
        number = int(inc["seat"].split("/")[1])
        c = by_car.get(number, {"laps": [], "alarm_laps": [], "baseline_alarm_laps": []})
        p = problem[inc["id"]]
        out[inc["id"]] = {"car": number, "grade": inc["grade"], "problem_lap": p,
                          "laps_completed": int(done[number]) if number in done.index else None,
                          "ready": pb.window_ready(c["laps"], p), "alarm_laps": c["alarm_laps"],
                          "baseline_alarm_laps": c["baseline_alarm_laps"]}
    return out


def lap_table(race: dict) -> pd.DataFrame:
    t = race["laps"][["car", "lap", "green", "clear"]]
    t = t.merge(race["x"], on=["car", "lap"], how="left").merge(race["y"], on=["car", "lap"], how="left")
    return t.sort_values(["car", "lap"])


def v1_rows(tables: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = [t[t["green"]].assign(car=event + "/" + t["car"].astype(str), rejected=t["x"].isna())
            for event, t in tables]
    return pd.concat(rows, ignore_index=True)[["car", "lap", "rejected"]]


def development(cfg: dict, incidents: list[dict]) -> int:
    a2cfg = cfg["a2"]
    skip = a2cfg.get("not_loaded", {})
    rules = {**cfg["problem_lap"], **a2cfg["problem_lap"]}
    gap = float((cfg.get("a3") or {}).get("detection_gap_s", pb.DETECTION_GAP_S))
    races, reports = [], []
    for r in cfg["races"] + a2cfg["test_races"]:
        if r["event"] in skip:
            print(f"{r['event']}: not loaded ({skip[r['event']]})")
            continue
        races.append(load_race(r, cfg["year"], gap))
    healthy_x = [series(r["x"], "x")[c] for r in races for c in sorted(healthy_cars(r, incidents))]
    healthy_y = [series(r["y"], "y")[c] for r in races for c in sorted(healthy_cars(r, incidents))
                 if c in set(r["y"]["car"])]
    sigma = pb.noise_scale([x for _, x in healthy_x])
    if not sigma > 0:
        print(f"No noise scale from {len(healthy_x)} healthy car-races: the design stops here.")
        return 0
    h, h_table = pb.choose_h(healthy_x, sigma)
    sigma_y = pb.noise_scale([y for _, y in healthy_y])
    h_y, h_table_y = pb.choose_h(healthy_y, sigma_y) if sigma_y > 0 else (None, [])
    print(f"A3 noise scale (median over {len(healthy_x)} healthy car-races of sd(lap-to-lap change in x)/sqrt 2): "
          f"{sigma:.5f}; h = {h} at a target of {pb.H_TARGET} alarm episodes per healthy car-race")
    print(f"Baseline noise scale {sigma_y:.5f}; h = {h_y}")
    tables, windows = [], {}
    for race in races:
        cars = monitor(race, sigma, h or np.inf, sigma_y if sigma_y > 0 else np.inf, h_y or np.inf, incidents)
        found = incident_windows(race, incidents, rules, cars)
        windows.update(found)
        for k, w in found.items():
            car = next(c for c in cars if c["number"] == w["car"])
            near = [(lap, x, s) for lap, x, s in zip(car["laps"], car["x"], car["S"])
                    if w["problem_lap"] is not None and w["problem_lap"] - 10 < lap <= w["problem_lap"]]
            print(f"  {k}: problem lap {w['problem_lap']}, window {'ready' if w['ready'] else 'NOT ready'}, "
                  f"alarms {w['alarm_laps']}, baseline alarms {w['baseline_alarm_laps']}; last laps (lap, x, S) {near}")
        t = lap_table(race)
        tables.append((race["event"], t))
        save_csv(t, OUT / "development" / f"{slug(race['event'])}_laps.csv")
        green, n_clear, with_x = int(t["green"].sum()), int(t["clear"].sum()), int(t["x"].notna().sum())
        reports.append({"event": race["event"], "green": green, "clear": n_clear, "with_x": with_x,
                        "share": with_x / green if green else 0.0, "wet_laps": race["wet_laps"],
                        "low_grip_messages": race["low_grip_messages"],
                        "cells_per_bin": {int(k): int(v) for k, v in race["cells"].groupby("bin").size().items()},
                        "healthy_episodes": {c["driver"]: c["episodes"] for c in cars
                                             if c["healthy"] and c["episodes"]}})
    green = sum(r["green"] for r in reports)
    with_x = sum(r["with_x"] for r in reports)
    share = with_x / green if green else 0.0
    v1 = ph.v1(v1_rows(tables))
    print(f"Coverage: {with_x} of {green} green car-laps have an x ({share:.0%}); "
          f"C1's share for 2027 would be {pb.c1_share(share):.2f}")
    print(f"V1: {v1['late_rate']:.3f} of {v1['late_laps']} of each car's last five green laps have no x, "
          f"{v1['other_rate']:.3f} of {v1['other_laps']} of its other green laps: {'pass' if v1['pass'] else 'FAIL'}")
    if h is None:
        print(f"No h on the grid meets {pb.H_TARGET} alarm episodes per healthy car-race: the design stops here.")
    write(OUT / "development" / "summary.json",
          {"races": reports, "coverage": {"green": green, "with_x": with_x, "share": share},
           "c1_share": pb.c1_share(share), "v1": v1, "sigma": sigma, "h": h, "h_table": h_table,
           "baseline_sigma": sigma_y, "baseline_h": h_y, "baseline_h_table": h_table_y, "windows": windows})
    return 0


def race_2027(cfg: dict, cfg27: dict, labels: dict, event: str) -> int:
    why = refused(cfg)
    if why:
        print(f"Run refused: {why}. No 2027 data was read.")
        return 3
    race = next((r for r in cfg27["races"] if r["event"] == event), None)
    if race is None:
        print(f"Run refused: {event} is not in configs/pu_health_2027.yaml. No 2027 data was read.")
        return 3
    if event not in (labels.get("searched") or {}):
        print(f"Run refused: configs/pu_incidents_2027.yaml does not record that {event}'s labels were "
              "searched. Record and commit them first. No 2027 data was read.")
        return 3
    a3 = cfg["a3"]
    incidents = labels.get("incidents") or []
    no_lap = [i["id"] for i in incidents if i["event"] == event and i["grade"] == "A" and i["in_race"]
              and i.get("problem_lap") is None]
    if no_lap:
        print(f"Run refused: grade-A incidents with no problem lap: {', '.join(no_lap)}. No 2027 data was read.")
        return 3
    loaded = load_race(race, cfg27["year"], float(race.get("detection_gap_s", pb.DETECTION_GAP_S)))
    cars = monitor(loaded, a3["sigma"], a3["h"], a3["baseline_sigma"], a3["baseline_h"], incidents)
    rules = {i["id"]: i["problem_lap"] for i in incidents if i["event"] == event and i["in_race"]
             and i.get("problem_lap") is not None}
    windows = incident_windows(loaded, incidents, rules, cars)
    out = OUT / str(cfg27["year"])
    save_csv(lap_table(loaded), out / f"{slug(event)}_laps.csv")
    write(out / f"{slug(event)}.json", {"event": event, "cars": cars, "windows": windows,
                                        "low_grip_messages": loaded["low_grip_messages"],
                                        "wet_laps": loaded["wet_laps"]})
    for c in cars:
        if c["alarm_laps"]:
            print(f"  {c['driver']}: alarms on laps {c['alarm_laps']}")
    return 0


def season(cfg: dict, cfg27: dict, labels: dict) -> int:
    why = refused(cfg)
    if why:
        print(f"Run refused: {why}.")
        return 3
    out = OUT / str(cfg27["year"])
    missing = [r["event"] for r in cfg27["races"] if not (out / f"{slug(r['event'])}.json").exists()]
    if missing:
        print("No output yet for: " + ", ".join(missing) + ". Run each with --race first.")
        return 2
    tables, results = [], []
    for r in cfg27["races"]:
        tables.append((r["event"], pd.read_csv(out / f"{slug(r['event'])}_laps.csv")))
        results.append(json.loads((out / f"{slug(r['event'])}.json").read_text()))
    v1 = ph.v1(v1_rows(tables))
    green = sum(int(t["green"].sum()) for _, t in tables)
    with_x = sum(int(t["x"].notna().sum()) for _, t in tables)
    windows = {k: w for res in results for k, w in res["windows"].items()}
    grade_a = {k: w for k, w in windows.items() if w["grade"] == "A"}
    counted = {k: w["ready"] for k, w in grade_a.items()
               if w["laps_completed"] is not None and w["laps_completed"] >= pb.C1_MIN_LAPS}
    c1 = pb.c1(green, with_x, counted, float(cfg["a3"]["c1_share"]))
    print(f"V1: {v1['late_rate']:.3f} of {v1['late_laps']} late green laps without x, {v1['other_rate']:.3f} of "
          f"{v1['other_laps']} others: {'pass' if v1['pass'] else 'FAIL'}")
    print(f"C1: {with_x} of {green} green car-laps have an x ({c1['share']:.0%}, at least {c1['threshold']:.0%} "
          f"needed); {sum(counted.values())} of {len(counted)} grade-A windows ready: "
          f"{'pass' if c1['pass'] else 'FAIL'}")
    summary = {"v1": v1, "c1": c1, "windows": windows}
    if not (v1["pass"] and c1["pass"]):
        write(out / "season.json", summary)
        print("A check failed: no prediction is read and this registration ends.")
        return 1
    ready = {k: w for k, w in grade_a.items() if w["ready"]}
    problem = {k: w["problem_lap"] for k, w in ready.items()}
    summary["ph1"] = pb.ph1({k: w["alarm_laps"] for k, w in ready.items()}, problem)
    summary["ph2"] = pb.ph2({res["event"]: (sum(len(c["episodes"]) for c in res["cars"] if c["healthy"]),
                                            sum(1 for c in res["cars"] if c["healthy"])) for res in results})
    summary["reported"] = {
        "baseline_ph1": pb.ph1({k: w["baseline_alarm_laps"] for k, w in ready.items()}, problem),
        "baseline_ph2": pb.ph2({res["event"]: (sum(len(c["baseline_episodes"]) for c in res["cars"] if c["healthy"]),
                                               sum(1 for c in res["cars"] if c["healthy"])) for res in results}),
        "lead_laps": {k: w["problem_lap"] - min(w["alarm_laps"]) for k, w in ready.items()
                      if any(a <= w["problem_lap"] for a in w["alarm_laps"])},
        "not_ready_or_grade_b": {k: w for k, w in windows.items() if k not in ready},
    }
    write(out / "season.json", summary)
    p1, p2 = summary["ph1"], summary["ph2"]
    verdict = {True: "pass", False: "FAIL", None: "no verdict"}[p1["pass"]]
    print(f"PH1: {p1['flagged']} of {p1['incidents']} grade-A incidents flagged within {pb.WINDOW} laps "
          f"{p1['hits']}: {verdict}")
    print(f"PH2: {p2['episodes']} alarm episodes on {p2['car_races']} healthy car-races, rate {p2['rate']:.3f} "
          f"(95% {np.round(p2['interval_95'], 3).tolist() if p2['interval_95'] else None}): "
          f"{'pass' if p2['pass'] else 'FAIL'}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--race", metavar="EVENT", help="run once on one 2027 race, after its labels are recorded")
    mode.add_argument("--season", action="store_true", help="checks and predictions after the last 2027 race")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((CONFIGS / "pu_health_2026.yaml").read_text())
    if not (args.race or args.season):
        incidents = yaml.safe_load((CONFIGS / "pu_incidents_2026.yaml").read_text())["incidents"]
        return development(cfg, incidents)
    cfg27 = yaml.safe_load((CONFIGS / "pu_health_2027.yaml").read_text())
    labels = yaml.safe_load((CONFIGS / "pu_incidents_2027.yaml").read_text()) or {}
    return race_2027(cfg, cfg27, labels, args.race) if args.race else season(cfg, cfg27, labels)


if __name__ == "__main__":
    sys.exit(main())
