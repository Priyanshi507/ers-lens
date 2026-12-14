import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pu_health_a2 as a2  # noqa: E402

T0 = pd.Timestamp("2026-05-24 18:00", tz="UTC")
CARS = {63: ("RUS", "Mercedes", 1.000), 12: ("ANT", "Mercedes", 1.002), 16: ("LEC", "Ferrari", 0.998),
        44: ("HAM", "Ferrari", 1.001), 1: ("NOR", "McLaren", 1.003), 81: ("PIA", "McLaren", 0.999),
        3: ("VER", "Red Bull Racing", 1.002), 6: ("HAD", "Red Bull Racing", 0.997)}
N_LAPS = 30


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
        v = v * (scale if thr == 100 else 1.0) + rng.normal(0, 0.3)
        rows.append({"time_s": t, "distance_m": d, "speed_kmh": v, "throttle": thr, "brake": brake,
                     "gear": 8 if v > 200 else 5, "rpm": v * 40})
        d += v / 3.6 * dt
        t += dt
    return pd.DataFrame(rows)


def fake_race(fault_car=63, fault_from=20):
    laps, tel = [], {}
    for number, (acronym, _, pace) in CARS.items():
        start, frames = T0, []
        for lap in range(1, N_LAPS + 1):
            scale = pace * (0.97 if number == fault_car and lap >= fault_from else 1.0)
            df = lap_tel(scale, seed=number * 100 + lap)
            dur = float(df["time_s"].iloc[-1])
            laps.append({"driver_number": number, "lap_number": lap, "date_start": start.isoformat(),
                         "lap_duration": dur, "is_pit_out_lap": lap == 16 and number == 44})
            frames.append(df.assign(lap=lap, compound="MEDIUM", pit_in=lap == 15 and number == 44,
                                    pit_out=lap == 16 and number == 44))
            start = start + pd.Timedelta(seconds=dur)
        tel[acronym] = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(laps), tel


@pytest.fixture
def race(monkeypatch, tmp_path):
    laps, tel = fake_race()
    lap_s = laps["lap_duration"].iloc[0]
    sc_start = T0 + pd.Timedelta(seconds=lap_s * 9.5)
    sc_end = sc_start + pd.Timedelta(seconds=lap_s * 1.2)
    messages = [{"date": sc_start.isoformat(), "message": "SAFETY CAR DEPLOYED"},
                {"date": sc_end.isoformat(), "message": "SAFETY CAR IN THIS LAP"}]
    of = a2.openf1
    monkeypatch.setattr(of, "session_key", lambda year, date, kind: 1 if kind == "R" else 2)
    monkeypatch.setattr(of, "reference_lap", lambda key, unit: (lap_tel(seed=1), None))
    monkeypatch.setattr(of, "race_laps", lambda key: laps)
    monkeypatch.setattr(of, "get", lambda endpoint, *f: messages if endpoint == "race_control" else [])
    monkeypatch.setattr(of, "drivers", lambda key: pd.DataFrame(
        [{"driver_number": n, "name_acronym": a, "team_name": t} for n, (a, t, _) in CARS.items()]))
    monkeypatch.setattr(of, "driver_race", lambda key, acronym: tel[acronym])
    monkeypatch.setattr(a2.pilot, "results", lambda year, date: pd.DataFrame(
        [{"number": n, "laps": 29 if n == 63 else N_LAPS, "status": "Retired" if n == 63 else "Finished"}
         for n in CARS]))
    monkeypatch.setattr(a2, "OUT", tmp_path / "out")
    log = tmp_path / "research_log.md"
    log.write_text("## 2026-12-13: Power-unit health monitor, A2 code, before it is run\n")
    monkeypatch.setattr(a2, "LOG", log)
    incidents = [{"id": "can-rus", "event": "Canada", "seat": "mercedes/63", "grade": "A", "in_race": True}]
    cfg = {"year": 2026, "races": [{"event": "Canada", "date": "2026-05-24", "role": "pilot"}],
           "problem_lap": {"can-rus": 21},
           "a2": {"test_races": [{"event": "Canada", "date": "2026-05-24"}], "problem_lap": {"can-rus": 21},
                  "laps_completed": {"can-rus": 29}}}
    return cfg, incidents, log


def test_development_reports_coverage_and_never_runs_the_detector(race, monkeypatch, capsys):
    cfg, incidents, _ = race
    monkeypatch.setattr(a2.ph, "alarms", lambda *a, **k: pytest.fail("development ran the detector"))
    assert a2.development(cfg, incidents) == 0
    out = json.loads((a2.OUT / "development" / "summary.json").read_text())
    report = out["races"][0]
    assert report["windows"] == {"can-rus": True}
    assert report["coverage"]["share"] > 0.7
    used = [s for s in report["straights"] if s["used"]]
    assert len(used) == 1 and used[0]["lower_kmh"] == 170.0 and used[0]["upper_kmh"] == 280.0
    assert out["v1"]["pass"] and out["c1"]["share"] == report["coverage"]["share"]
    assert 0 < out["prior_scale"] < 0.1
    printed = capsys.readouterr().out
    assert "Prior scale" in printed and "alarm" not in printed.lower()


def test_green_laps_exclude_lap_one_pit_laps_and_the_safety_car(race):
    cfg, _, _ = race
    r = a2.load_race(cfg["races"][0], 2026)
    green = r["laps"][r["laps"]["green"]]
    assert 1 not in green["lap"].tolist()
    assert not {10, 11}.intersection(green[green["car"] == 16]["lap"])
    assert not {15, 16}.intersection(green[green["car"] == 44]["lap"])
    assert set(r["x"]["lap"]).issubset(set(green["lap"]))


def test_test_run_refuses_before_reading_anything(race, monkeypatch, capsys):
    cfg, incidents, _ = race
    cfg["a2"]["prior_scale"] = 0.03
    monkeypatch.setattr(a2.openf1, "session_key", lambda *a: pytest.fail("read data before the freeze"))
    assert a2.test(cfg, incidents) == 3
    assert "A2 values frozen" in capsys.readouterr().out


def test_refused_needs_both_the_log_entry_and_a_prior_scale(race):
    cfg, _, log = race
    log.write_text(log.read_text() + "## 2026-12-14: Power-unit health monitor, A2 values frozen\n")
    assert "prior_scale" in a2.refused(cfg, log)
    for bad in (0, -1.0, True, "0.03"):
        cfg["a2"]["prior_scale"] = bad
        assert a2.refused(cfg, log)
    cfg["a2"]["prior_scale"] = 0.03
    assert a2.refused(cfg, log) is None
    log.write_text("Some text naming A2 values frozen outside a heading\n")
    assert a2.refused(cfg, log)


def test_test_run_flags_the_fault_and_reads_the_predictions(race, monkeypatch, capsys):
    cfg, incidents, log = race
    monkeypatch.setattr(a2.pg, "C1_WINDOWS", 1)
    log.write_text(log.read_text() + "## 2026-12-14: Power-unit health monitor, A2 values frozen\n")
    assert a2.development(cfg, incidents) == 0
    cfg["a2"]["prior_scale"] = json.loads((a2.OUT / "development" / "summary.json").read_text())["prior_scale"]
    assert a2.test(cfg, incidents) == 0
    out = json.loads((a2.OUT / "test" / "summary.json").read_text())
    assert out["ph1"]["hits"] == {"can-rus": True}
    assert out["ph2"]["car_races"] == 7
    assert out["ph2"]["episodes"] <= 1
    lap_table = pd.read_csv(a2.OUT / "test" / "canada_laps.csv")
    assert set(lap_table["car"]) == set(CARS)
    assert "PH1: 1 of 1" in capsys.readouterr().out


def test_test_run_stops_when_laps_completed_differ(race, capsys):
    cfg, incidents, log = race
    log.write_text(log.read_text() + "## 2026-12-14: Power-unit health monitor, A2 values frozen\n")
    cfg["a2"]["prior_scale"] = 0.03
    cfg["a2"]["laps_completed"] = {"can-rus": 30}
    assert a2.test(cfg, incidents) == 2
    assert "29 laps completed, 30 registered" in capsys.readouterr().out
    assert not (a2.OUT / "test" / "summary.json").exists()


def test_test_run_skips_a_race_listed_as_not_loaded(race, monkeypatch, capsys):
    cfg, incidents, log = race
    monkeypatch.setattr(a2.pg, "C1_WINDOWS", 1)
    log.write_text(log.read_text() + "## 2026-12-14: Power-unit health monitor, A2 values frozen\n")
    cfg["a2"]["prior_scale"] = 0.03
    cfg["a2"]["test_races"].append({"event": "Australia", "date": "2026-03-08"})
    cfg["a2"]["not_loaded"] = {"Australia": "OpenF1 lap table holds 45 of the 1,003 laps Jolpica times"}
    session_key = a2.openf1.session_key
    monkeypatch.setattr(a2.openf1, "session_key", lambda year, date, kind: pytest.fail("read Australia")
                        if date.month == 3 else session_key(year, date, kind))
    assert a2.test(cfg, incidents) == 0
    out = json.loads((a2.OUT / "test" / "summary.json").read_text())
    assert list(out["not_loaded"]) == ["Australia"] and [r["event"] for r in out["races"]] == ["Canada"]
    assert "Australia: not loaded" in capsys.readouterr().out


def test_test_run_checks_every_lap_table_before_any_telemetry(race, monkeypatch, capsys):
    cfg, incidents, log = race
    log.write_text(log.read_text() + "## 2026-12-14: Power-unit health monitor, A2 values frozen\n")
    cfg["a2"]["prior_scale"] = 0.03
    cfg["a2"]["test_races"].append({"event": "Australia", "date": "2026-03-08"})
    race_laps = a2.openf1.race_laps

    def laps(key):
        if key == 9:
            raise LookupError("OpenF1 lap table has 45 of the 1003 laps Jolpica times")
        return race_laps(key)

    monkeypatch.setattr(a2.openf1, "session_key", lambda year, date, kind: 9 if date.month == 3 else 1)
    monkeypatch.setattr(a2.openf1, "race_laps", laps)
    monkeypatch.setattr(a2.openf1, "driver_race", lambda *a: pytest.fail("read telemetry"))
    assert a2.test(cfg, incidents) == 2
    assert "Australia: OpenF1 lap table has 45" in capsys.readouterr().out
    assert not (a2.OUT / "test" / "summary.json").exists()


def test_not_loaded_must_name_a_test_race(race):
    cfg, incidents, log = race
    log.write_text(log.read_text() + "## 2026-12-14: Power-unit health monitor, A2 values frozen\n")
    cfg["a2"]["prior_scale"] = 0.03
    cfg["a2"]["not_loaded"] = {"Austrlia": "typo"}
    with pytest.raises(ValueError, match="not test races"):
        a2.test(cfg, incidents)
