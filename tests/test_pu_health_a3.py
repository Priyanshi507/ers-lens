import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pu_health_a3 as a3  # noqa: E402

T0 = pd.Timestamp("2026-05-24 18:00", tz="UTC")
CARS = {63: ("RUS", 1.000), 12: ("ANT", 1.002), 16: ("LEC", 0.998), 44: ("HAM", 1.001),
        1: ("NOR", 1.003), 81: ("PIA", 0.999), 3: ("VER", 1.002), 6: ("HAD", 0.997)}
SPACING_S = 6.0
N_LAPS = 30
FAULT_CAR, FAULT_FROM = 63, 20


def profile(d):
    """Speed, throttle and brake along a 5 km lap: one long straight from 1000 m, braking at 2200 m."""
    if 1000 <= d < 2200:
        return 150 + (d - 1000) * 0.15, 100.0, False
    if 2200 <= d < 2300:
        return 100.0, 0.0, True
    return 140.0, 30.0, False


def lap_tel(scale=1.0, seed=0, dt=0.25):
    rng = np.random.default_rng(seed)
    rows, d, t = [], 0.0, 0.0
    while d < 5000:
        v, thr, brake = profile(d)
        if thr == 100:
            v = 150 + (v - 150) * scale
        v = v + rng.normal(0, 0.3)
        rows.append({"time_s": t, "distance_m": d, "speed_kmh": v, "throttle": thr, "brake": brake,
                     "gear": 8 if v > 200 else 5, "rpm": v * 40})
        d += v / 3.6 * dt
        t += dt
    return pd.DataFrame(rows)


def fake_race(compound=lambda lap: "MEDIUM"):
    """Eight cars SPACING_S apart; from FAULT_FROM, FAULT_CAR gains speed 5% more slowly on the straight.
    Lap times differ only by noise, so the gaps stay close to where they started."""
    laps, tel = [], {}
    lap_s = float(lap_tel()["time_s"].iloc[-1])
    for i, (number, (acronym, pace)) in enumerate(CARS.items()):
        frames, rng = [], np.random.default_rng(number)
        start = T0 + pd.Timedelta(seconds=i * SPACING_S)
        for lap in range(1, N_LAPS + 1):
            scale = pace * (0.95 if number == FAULT_CAR and lap >= FAULT_FROM else 1.0)
            df = lap_tel(scale, seed=number * 100 + lap)
            dur = lap_s + float(rng.normal(0, 0.03))
            laps.append({"driver_number": number, "lap_number": lap, "date_start": start.isoformat(),
                         "lap_duration": dur, "is_pit_out_lap": lap == 16 and number == 44})
            start = start + pd.Timedelta(seconds=dur)
            frames.append(df.assign(lap=lap, compound=compound(lap), pit_in=lap == 15 and number == 44,
                                    pit_out=lap == 16 and number == 44))
        tel[acronym] = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(laps), tel, lap_s


def install(monkeypatch, tmp_path, messages_extra=(), compound=lambda lap: "MEDIUM"):
    laps, tel, lap_s = fake_race(compound)
    at = lambda n: (T0 + pd.Timedelta(seconds=lap_s * n)).isoformat()  # noqa: E731
    messages = [{"date": at(0.5), "message": "OVERTAKE ENABLED"},
                {"date": at(9.5), "message": "SAFETY CAR DEPLOYED"},
                {"date": at(10.7), "message": "SAFETY CAR IN THIS LAP"},
                {"date": at(11.5), "message": "OVERTAKE ENABLED"},
                *({"date": at(n), "message": m} for n, m in messages_extra)]
    of = a3.openf1
    monkeypatch.setattr(of, "session_key", lambda year, date, kind: 1 if kind == "R" else 2)
    monkeypatch.setattr(of, "reference_lap", lambda key, unit: (lap_tel(seed=1), None))
    monkeypatch.setattr(of, "race_laps", lambda key: laps)
    monkeypatch.setattr(of, "get", lambda endpoint, *f: messages if endpoint == "race_control" else [])
    monkeypatch.setattr(of, "drivers", lambda key: pd.DataFrame(
        [{"driver_number": n, "name_acronym": a} for n, (a, _) in CARS.items()]))
    monkeypatch.setattr(of, "driver_race", lambda key, acronym: tel[acronym])
    monkeypatch.setattr(a3.a2.pilot, "results", lambda year, date: pd.DataFrame(
        [{"number": n, "laps": 29 if n == FAULT_CAR else N_LAPS, "status": "Retired" if n == FAULT_CAR else "Finished"}
         for n in CARS]))
    monkeypatch.setattr(a3, "OUT", tmp_path / "out")
    log = tmp_path / "research_log.md"
    log.write_text("## 2026-12-15 (later): Power-unit health monitor, A3 registered before any code\n")
    monkeypatch.setattr(a3, "LOG", log)
    return log, lap_s


@pytest.fixture
def race(monkeypatch, tmp_path):
    log, _ = install(monkeypatch, tmp_path)
    incidents = [{"id": "can-rus", "event": "Canada", "seat": "mercedes/63", "grade": "A", "in_race": True}]
    cfg = {"year": 2026, "races": [{"event": "Canada", "date": "2026-05-24"}], "problem_lap": {"can-rus": 21},
           "a2": {"test_races": [], "problem_lap": {}},
           "a3": {"detection_gap_s": 1.0, "sigma": None, "h": None, "baseline_sigma": None,
                  "baseline_h": None, "c1_share": None}}
    return cfg, incidents, log


def test_green_and_clear_laps(race):
    cfg, _, _ = race
    r = a3.load_race(cfg["races"][0], 2026, 1.0)
    laps = r["laps"]
    green = laps[laps["green"]]
    assert 1 not in green["lap"].tolist()
    assert not {10, 11}.intersection(green["lap"])
    assert not {15, 16}.intersection(green[green["car"] == 44]["lap"])
    clear = laps[laps["clear"]]
    assert clear["green"].all()
    assert set(r["x"].set_index(["car", "lap"]).index) <= set(clear.set_index(["car", "lap"]).index)
    assert len(r["x"]) > 0.8 * len(green)


def test_cars_closer_than_the_detection_gap_plus_the_margin_are_not_clear(race):
    cfg, _, _ = race
    r = a3.load_race(cfg["races"][0], 2026, detection_gap=SPACING_S)
    laps = r["laps"]
    assert set(laps[laps["clear"]]["car"]) == {list(CARS)[0]}


def test_wet_and_low_grip_laps_are_not_green(monkeypatch, tmp_path):
    _, lap_s = install(monkeypatch, tmp_path, compound=lambda lap: "INTERMEDIATE" if lap in (5, 6) else "MEDIUM",
                       messages_extra=[(19.5, "LOW GRIP CONDITIONS DECLARED"), (22.9, "LOW GRIP CONDITIONS ENDED")])
    r = a3.load_race({"event": "Canada", "date": "2026-05-24"}, 2026, 1.0)
    green = r["laps"][r["laps"]["green"]]
    assert not {5, 6, 20, 21, 22, 23}.intersection(green["lap"])
    assert 24 in set(green["lap"]) and r["wet_laps"] == [5, 6] and len(r["low_grip_messages"]) == 2


def test_development_finds_sigma_and_h_and_the_fault_alarms_in_its_window(race, capsys):
    cfg, incidents, _ = race
    assert a3.development(cfg, incidents) == 0
    out = json.loads((a3.OUT / "development" / "summary.json").read_text())
    assert 0 < out["sigma"] < 0.02 and out["h"] is not None
    assert out["baseline_sigma"] > 0 and out["baseline_h"] is not None
    assert out["h_table"][0]["car_races"] == 7
    w = out["windows"]["can-rus"]
    assert w["ready"] and w["problem_lap"] == 21 and any(18 < a <= 21 for a in w["alarm_laps"])
    assert out["v1"]["pass"] and out["coverage"]["share"] > 0.8
    assert out["c1_share"] == a3.pb.c1_share(out["coverage"]["share"])
    assert (a3.OUT / "development" / "canada_laps.csv").exists()
    assert "can-rus: problem lap 21, window ready" in capsys.readouterr().out


def frozen(cfg, log, tmp_path):
    log.write_text(log.read_text() + "## 2027-02-20: Power-unit health monitor, A3 values frozen\n")
    cfg["a3"].update({"sigma": 0.005, "h": 3.5, "baseline_sigma": 0.002, "baseline_h": 3.5, "c1_share": 0.45})
    cfg27 = {"year": 2027, "races": [{"event": "Canada", "date": "2027-05-23", "detection_gap_s": 1.0}]}
    labels = {"searched": {"Canada": "2027-05-25"},
              "incidents": [{"id": "can27-rus", "event": "Canada", "seat": "mercedes/63", "grade": "A",
                             "in_race": True, "problem_lap": 21}]}
    return cfg27, labels


def test_refused_needs_the_log_entry_and_every_frozen_value(race, tmp_path):
    cfg, _, log = race
    assert "A3 values frozen" in a3.refused(cfg, log)
    frozen(cfg, log, tmp_path)
    assert a3.refused(cfg, log) is None
    for name in a3.FROZEN_VALUES:
        for bad in (None, 0, -1.0, True, "0.1"):
            c = {"a3": {**cfg["a3"], name: bad}}
            assert name in a3.refused(c, log)
    log.write_text("A3 values frozen, outside a heading\n")
    assert a3.refused(cfg, log)


def test_a_2027_race_is_refused_before_any_data_without_its_labels(race, monkeypatch, tmp_path, capsys):
    cfg, _, log = race
    cfg27, labels = frozen(cfg, log, tmp_path)
    monkeypatch.setattr(a3.openf1, "session_key", lambda *a: pytest.fail("read data"))
    assert a3.race_2027(cfg, cfg27, {"searched": {}, "incidents": []}, "Canada") == 3
    assert "labels were searched" in capsys.readouterr().out
    assert a3.race_2027(cfg, cfg27, labels, "Monaco") == 3
    labels["incidents"][0]["problem_lap"] = None
    assert a3.race_2027(cfg, cfg27, labels, "Canada") == 3
    assert "no problem lap: can27-rus" in capsys.readouterr().out
    cfg["a3"]["h"] = None
    assert a3.race_2027(cfg, cfg27, labels, "Canada") == 3


def test_a_2027_race_and_the_season(race, tmp_path, capsys):
    cfg, _, log = race
    cfg27, labels = frozen(cfg, log, tmp_path)
    assert a3.season(cfg, cfg27, labels) == 2
    assert a3.race_2027(cfg, cfg27, labels, "Canada") == 0
    res = json.loads((a3.OUT / "2027" / "canada.json").read_text())
    w = res["windows"]["can27-rus"]
    assert w["ready"] and any(18 < a <= 21 for a in w["alarm_laps"])
    assert sum(c["healthy"] for c in res["cars"]) == 7
    assert a3.season(cfg, cfg27, labels) == 0
    out = json.loads((a3.OUT / "2027" / "season.json").read_text())
    assert out["v1"]["pass"] and out["c1"]["pass"]
    assert out["ph1"]["hits"] == {"can27-rus": True} and out["ph1"]["pass"] is None
    assert out["ph2"]["car_races"] == 7
    assert "PH1: 1 of 1" in capsys.readouterr().out


def test_configs_have_every_a3_value_and_the_2027_files():
    root = Path(__file__).resolve().parents[1] / "configs"
    cfg = yaml.safe_load((root / "pu_health_2026.yaml").read_text())
    assert set(a3.FROZEN_VALUES) <= set(cfg["a3"]) and cfg["a3"]["detection_gap_s"] == 1.0
    assert yaml.safe_load((root / "pu_health_2027.yaml").read_text())["year"] == 2027
    labels = yaml.safe_load((root / "pu_incidents_2027.yaml").read_text())
    assert set(labels) == {"searched", "incidents"}
