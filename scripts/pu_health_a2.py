"""Power-unit health monitor, amendment A2 (docs/research_log.md, 2026-12-12): gate times on the
flat-out part of each straight, referenced to the field.

    ERSLENS_SOURCE=openf1 python scripts/pu_health_a2.py          development, the seven pilot races
    ERSLENS_SOURCE=openf1 python scripts/pu_health_a2.py --test   the test races, once

Development reports the gates, coverage per race and per incident window, V1, C1 and the prior scale.
It never runs the detector, so no value can be chosen by looking at alarms. The test run refuses to
start, before it reads anything, until docs/research_log.md has a dated entry whose heading says
"A2 values frozen" and configs/pu_health_2026.yaml has a2.prior_scale. A test race listed in
a2.not_loaded is reported and skipped; every other test race's lap table is checked before any
telemetry is read. Writes results/pu_health_a2/.

Exit codes: 0 done; 1 V1 or C1 failed on the test races, so no prediction is read; 2 a lap table is
incomplete, or a problem lap or a laps-completed count does not match its registration; 3 the test run
was refused.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pu_health_pilot as pilot
import yaml

from erslens import openf1
from erslens import pu_gates as pg
from erslens import pu_health as ph
from erslens.ingest import POS_UNIT_M

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "docs" / "research_log.md"
OUT = ROOT / "results" / "pu_health_a2"
FROZEN = re.compile(r"^## \d{4}-\d{2}-\d{2}: .*A2 values frozen", re.MULTILINE)


class Mismatch(Exception):
    pass


def write(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(summary, indent=1, default=str))


def refused(cfg: dict, log: Path | None = None) -> str | None:
    """Why the test run may not start yet, or None."""
    if not FROZEN.search((log or LOG).read_text()):
        return "the research log has no dated entry whose heading says 'A2 values frozen'"
    scale = cfg["a2"].get("prior_scale")
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or scale <= 0:
        return "configs/pu_health_2026.yaml has no positive a2.prior_scale"
    return None


def load_race(race: dict, year: int) -> dict:
    """Gate times for every green lap of every car, with s1, s2 and x."""
    date = pd.Timestamp(race["date"])
    key, key_q = openf1.session_key(year, date, "R"), openf1.session_key(year, date, "Q")
    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    length_m = float(ref["distance_m"].iloc[-1])
    table = pg.straights(ref)
    laps = openf1.race_laps(key)
    periods = ph.neutral_periods(openf1.get("race_control", ("session_key", key)),
                                 openf1.lap_windows(laps)["end"].max())
    lap_rows, samples, kept, names = [], [], [], {}
    for d in openf1.drivers(key).itertuples():
        tel = openf1.driver_race(key, d.name_acronym)
        if tel.empty:
            continue
        number = int(d.driver_number)
        names[number] = d.name_acronym
        windows = openf1.lap_windows(laps[laps["driver_number"] == number]).set_index("lap_number")
        windows = windows[~windows.index.duplicated()]
        for lap_no, lap in tel.groupby("lap"):
            lap = lap.reset_index(drop=True)
            w = windows.loc[lap_no] if lap_no in windows.index else None
            neutral = w is None or ph.overlaps(w["start"], w["end"], periods)
            pit = bool(lap["pit_in"].iloc[0] or lap["pit_out"].iloc[0])
            green = lap_no != 1 and not pit and not neutral
            lap_rows.append({"car": number, "lap": int(lap_no), "green": green, "pit": pit,
                             "start": None if w is None else w["start"], "end": None if w is None else w["end"]})
            if not green:
                continue
            arrays = pg.lap_arrays(lap, length_m)
            found = pg.runs(arrays, table)
            kept.append((number, int(lap_no), arrays, found))
            samples += [{"straight": i, "start_kmh": float(arrays["v"][r[0]]),
                         "peak_kmh": float(arrays["v"][r[0]:r[1] + 1].max())} for i, r in enumerate(found) if r]
    gate_table = pg.gates(pd.DataFrame(samples, columns=["straight", "start_kmh", "peak_kmh"]))
    used = gate_table[gate_table["used"]]
    rows = []
    for number, lap_no, arrays, found in kept:
        for g in used.itertuples():
            s = table.iloc[g.straight]
            t, status = pg.gate_time(arrays, found[g.straight], s.start_m, s.end_m, g.lower_kmh, g.upper_kmh)
            rows.append({"car": number, "lap": lap_no, "straight": g.straight, "gate_s": t, "status": status})
    gate_rows = pd.DataFrame(rows, columns=["car", "lap", "straight", "gate_s", "status"])
    gate_rows["s1"] = pg.own_s1(gate_rows)
    gate_rows["s2"] = pg.field_s2(gate_rows)
    print(f"{race['event']}: straights found {len(table)}, used {len(used)}: "
          + ", ".join(f"{table.start_m[g.straight]:.0f}-{table.end_m[g.straight]:.0f} m at "
                      f"{g.lower_kmh:.0f}-{g.upper_kmh:.0f} km/h" for g in used.itertuples()))
    return {"event": race["event"], "date": date, "periods": periods, "names": names,
            "classified": pilot.results(year, date), "laps": pd.DataFrame(lap_rows),
            "straights": table.join(gate_table.set_index("straight")).reset_index(names="straight"),
            "gates": gate_rows, "x": pg.lap_x(gate_rows)}


def problem_laps(race: dict, incidents: list[dict], rules: dict) -> dict:
    """Problem lap of each incident of this race that has a registered rule; None where the car has no
    telemetry."""
    out = {}
    for inc in incidents:
        if inc["event"] != race["event"] or inc["id"] not in rules:
            continue
        number = int(inc["seat"].split("/")[1])
        car = race["laps"][race["laps"]["car"] == number] if len(race["laps"]) else race["laps"]
        if car.empty:
            print(f"  {inc['id']}: car {number} has no telemetry")
            out[inc["id"]] = None
            continue
        out[inc["id"]] = pilot.problem_lap(rules[inc["id"]], number, race["classified"], car, race["periods"])
    return out


def check_laps_completed(race: dict, incidents: list[dict], expected: dict) -> None:
    done = race["classified"].set_index("number")["laps"]
    for inc in incidents:
        if inc["event"] == race["event"] and inc["id"] in expected:
            number = int(inc["seat"].split("/")[1])
            got = int(done[number]) if number in done.index else None
            if got != expected[inc["id"]]:
                raise Mismatch(f"{inc['id']}: the classification gives {got} laps completed, "
                               f"{expected[inc['id']]} registered")


def race_report(race: dict, incidents: list[dict], problem: dict) -> dict:
    green = race["laps"][race["laps"]["green"]][["car", "lap"]]
    x = race["x"]
    cov = pg.coverage(green, x)
    status = race["gates"]["status"].value_counts().reindex(list(pg.STATUSES), fill_value=0)
    numbers = {i["id"]: int(i["seat"].split("/")[1]) for i in incidents if i["id"] in problem}
    ready = {k: pg.window_ready(x[x["car"] == numbers[k]]["lap"].tolist(), p) for k, p in problem.items()}
    short = race["gates"][race["gates"]["status"] == "short"].groupby("car").size()
    print(f"  green car-laps {cov['green']}, with x {cov['with_x']} ({cov['share']:.0%}); gate status "
          + ", ".join(f"{k} {v}" for k, v in status.items() if v))
    for k, p in problem.items():
        laps = x[x["car"] == numbers[k]]["lap"].tolist()
        window = [n for n in laps if p is not None and p - pg.WINDOW < n <= p]
        print(f"  {k}: problem lap {p}, x on window laps {window}, {'ready' if ready[k] else 'NOT ready'}")
    return {"event": race["event"], "coverage": cov, "status": {k: int(v) for k, v in status.items()},
            "windows": ready, "problem_laps": problem,
            "short_laps": {race["names"][c]: int(n) for c, n in short.items()},
            "straights": json.loads(race["straights"].round(1).to_json(orient="records"))}


def v1_rows(races: list[dict]) -> pd.DataFrame:
    rows = [r.assign(car=r["event"] + "/" + r["car"].astype(str)) for r in
            (x["gates"].assign(event=x["event"]) for x in races) if len(r)]
    out = pd.concat(rows, ignore_index=True)
    return out.assign(rejected=out["status"] != "ok")[["car", "lap", "rejected"]]


def checks(races: list[dict], reports: list[dict]) -> tuple[dict, dict]:
    v1 = ph.v1(v1_rows(races))
    green = sum(r["coverage"]["green"] for r in reports)
    with_x = sum(r["coverage"]["with_x"] for r in reports)
    ready = {k: v for r in reports for k, v in r["windows"].items()}
    c1 = pg.c1({"green": green, "with_x": with_x, "share": with_x / green if green else 0.0}, ready)
    print(f"V1: gate rules reject {v1['late_rate']:.3f} of {v1['late_laps']} gate readings on each car's last "
          f"five green laps, {v1['other_rate']:.3f} of {v1['other_laps']} on its other laps: "
          f"{'pass' if v1['pass'] else 'FAIL'}")
    print(f"C1: {with_x} of {green} green car-laps have an x ({c1['share']:.0%}), "
          f"{sum(ready.values())} of {len(ready)} incident windows ready: {'pass' if c1['pass'] else 'FAIL'}")
    return v1, c1


def x_series(race: dict) -> dict[int, pd.DataFrame]:
    return {car: g.sort_values("lap") for car, g in race["x"].groupby("car")}


def development(cfg: dict, incidents: list[dict]) -> int:
    races, reports = [], []
    for r in cfg["races"]:
        race = load_race(r, cfg["year"])
        races.append(race)
        reports.append(race_report(race, incidents, problem_laps(race, incidents, cfg["problem_lap"])))
    v1, c1 = checks(races, reports)
    scale = pg.prior_scale([g["x"].to_numpy() for race in races for g in x_series(race).values()])
    print(f"Prior scale, the median over car-races of sd(lap-to-lap change in x)/sqrt(2): {scale:.4f} s")
    out = OUT / "development"
    out.mkdir(parents=True, exist_ok=True)
    write(out / "summary.json", {"races": reports, "v1": v1, "c1": c1, "prior_scale": scale})
    return 0


def detect(race: dict, scale: float, incidents: list[dict]) -> list[dict]:
    here = {int(i["seat"].split("/")[1]): i for i in incidents if i["event"] == race["event"]}
    status = race["classified"].set_index("number")["status"]
    cars = []
    for number, g in x_series(race).items():
        x = g["x"].to_numpy()
        flags = ph.alarms(x, prior=pg.prior(scale))
        forest = ph.forest_flags(g[["s1", "x"]].to_numpy(), seed=number)
        inc = here.get(number)
        cars.append({"number": number, "driver": race["names"][number], "incident": None if inc is None else inc["id"],
                     "healthy": inc is None and number in status.index and pilot.finished(status[number]),
                     "laps": g["lap"].tolist(), "x": g["x"].round(4).tolist(), "s1": g["s1"].round(4).tolist(),
                     "alarm": flags.tolist(), "forest": forest.tolist(), "alarm_laps": g["lap"][flags].tolist(),
                     "episodes": [[int(g["lap"].iloc[a]), int(g["lap"].iloc[b])] for a, b in ph.episodes(flags)]})
    return cars


def test(cfg: dict, incidents: list[dict]) -> int:
    why = refused(cfg)
    if why:
        print(f"Test run refused: {why}. No test-race data was read.")
        return 3
    a2, scale = cfg["a2"], float(cfg["a2"]["prior_scale"])
    skip = a2.get("not_loaded", {})
    if set(skip) - {r["event"] for r in a2["test_races"]}:
        raise ValueError(f"a2.not_loaded names races that are not test races: {sorted(skip)}")
    test_races = [r for r in a2["test_races"] if r["event"] not in skip]
    events = {r["event"] for r in test_races}
    monitored = {i["id"] for i in incidents if i["grade"] == "A" and i["in_race"] and i["event"] in events
                 and i.get("monitorable", True)}
    if monitored != set(a2["problem_lap"]):
        raise ValueError(f"monitored incidents {sorted(monitored)} differ from a2.problem_lap")
    for event, why_not in skip.items():
        print(f"{event}: not loaded ({why_not})")
    incomplete = []
    for r in test_races:
        try:
            openf1.race_laps(openf1.session_key(cfg["year"], pd.Timestamp(r["date"]), "R"))
        except LookupError as e:
            incomplete.append(f"{r['event']}: {e}")
    if incomplete:
        print("Stopped before any telemetry was read: " + "; ".join(incomplete)
              + ". A dated amendment must settle it before any verdict.")
        return 2
    dataset = pd.read_csv(ROOT / "results" / "dataset" / "laps.csv")
    races, reports = [], []
    try:
        for r in test_races:
            race = load_race(r, cfg["year"])
            check_laps_completed(race, incidents, a2["laps_completed"])
            races.append(race)
            reports.append(race_report(race, incidents, problem_laps(race, incidents, a2["problem_lap"])))
    except (Mismatch, pilot.NoProblemLap) as e:
        print(f"Stopped: {e}. A dated amendment must settle it before any verdict.")
        return 2
    v1, c1 = checks(races, reports)
    out = OUT / "test"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"races": reports, "not_loaded": skip, "v1": v1, "c1": c1, "prior_scale": scale}
    if not (v1["pass"] and c1["pass"]):
        write(out / "summary.json", summary)
        print("A check failed: no prediction is read and this registration ends.")
        return 1
    cars = {race["event"]: detect(race, scale, incidents) for race in races}
    problem = {k: p for r in reports for k, p in r["problem_laps"].items()}
    alarm_laps = {c["incident"]: c["alarm_laps"] for cs in cars.values() for c in cs if c["incident"]}
    summary["ph1"] = ph.ph1(alarm_laps, problem)
    summary["ph1"]["problem_laps"] = problem
    can_alarm = ph.MIN_EARLIER + 2
    summary["ph2"] = pg.ph2({e: (sum(len(c["episodes"]) for c in cs if c["healthy"]),
                                 sum(1 for c in cs if c["healthy"] and len(c["laps"]) >= can_alarm))
                             for e, cs in cars.items()})
    ph3_rows = []
    for race in races:
        rows = dataset[pd.to_datetime(dataset["date"]) == race["date"].normalize()]
        clip = rows.set_index(["driver", "lap"])["clips"]
        for c in cars[race["event"]]:
            if c["healthy"]:
                ph3_rows += [{"clip": bool(clip[(c["driver"], lap)]), "alarm": a}
                             for lap, a in zip(c["laps"], c["alarm"]) if (c["driver"], lap) in clip.index]
    summary["ph3"] = ph.ph3(pd.DataFrame(ph3_rows, columns=["clip", "alarm"]), flag="clip")
    summary["reported"] = {
        "incident_cars": {c["incident"]: {"alarm_laps": c["alarm_laps"],
                                          "forest_laps": [lap for lap, f in zip(c["laps"], c["forest"]) if f]}
                          for cs in cars.values() for c in cs if c["incident"]},
        "healthy_episodes": {e: {c["driver"]: c["episodes"] for c in cs if c["healthy"] and c["episodes"]}
                             for e, cs in cars.items()},
        "forest_flags_healthy": int(sum(sum(c["forest"]) for cs in cars.values() for c in cs if c["healthy"])),
    }
    for e, cs in cars.items():
        pd.DataFrame([{"car": c["number"], "driver": c["driver"], "lap": lap, "s1": s1, "x": x, "alarm": a,
                       "forest": f, "healthy": c["healthy"], "incident": c["incident"]}
                      for c in cs for lap, s1, x, a, f in zip(c["laps"], c["s1"], c["x"], c["alarm"], c["forest"])]
                     ).to_csv(out / f"{e.lower().replace(' ', '_')}_laps.csv", index=False)
    write(out / "summary.json", summary)
    p1, p2, p3 = summary["ph1"], summary["ph2"], summary["ph3"]
    print(f"PH1: {sum(p1['hits'].values())} of {len(p1['hits'])} flagged within {pg.WINDOW} laps "
          f"{p1['hits']}: {'pass' if p1['pass'] else 'FAIL'}")
    print(f"PH2: {p2['episodes']} alarm episodes on {p2['car_races']} healthy car-races, rate {p2['rate']:.3f} "
          f"(95% {np.round(p2['interval_95'], 3).tolist()}): {'pass' if p2['pass'] else 'FAIL'}")
    print(f"PH3: alarm rate {p3['clip_rate']:.3f} on {p3['clip_laps']} clipping laps, {p3['other_rate']:.3f} "
          f"on {p3['other_laps']} other laps: {'pass' if p3['pass'] else 'FAIL'}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", action="store_true", help="run once on the sixteen test races")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((pilot.CONFIGS / "pu_health_2026.yaml").read_text())
    incidents = yaml.safe_load((pilot.CONFIGS / "pu_incidents_2026.yaml").read_text())["incidents"]
    return test(cfg, incidents) if args.test else development(cfg, incidents)


if __name__ == "__main__":
    sys.exit(main())
