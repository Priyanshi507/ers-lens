import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pu_health_pilot as pilot  # noqa: E402

T0 = pd.Timestamp("2026-05-24 18:00", tz="UTC")
CARS = {63: ("RUS", "Mercedes"), 12: ("ANT", "Mercedes"), 16: ("LEC", "Ferrari"), 44: ("HAM", "Ferrari")}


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


def fake_race(n_laps=30, fault_car=63, fault_from=20):
    laps, tel = [], {}
    for number in CARS:
        start, frames = T0, []
        for lap in range(1, n_laps + 1):
            scale = 0.97 if number == fault_car and lap >= fault_from else 1.0
            df = lap_tel(scale, seed=number * 100 + lap)
            dur = float(df["time_s"].iloc[-1])
            laps.append({"driver_number": number, "lap_number": lap, "date_start": start.isoformat(),
                         "lap_duration": dur, "is_pit_out_lap": lap == 16 and number == 44})
            frames.append(df.assign(lap=lap, compound="MEDIUM", pit_in=lap == 15 and number == 44,
                                    pit_out=lap == 16 and number == 44))
            start = start + pd.Timedelta(seconds=dur)
        tel[CARS[number][0]] = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(laps), tel


def test_pilot_runs_end_to_end_on_a_fake_race(monkeypatch, tmp_path):
    laps, tel = fake_race()
    lap_s = laps["lap_duration"].iloc[0]
    sc_start = T0 + pd.Timedelta(seconds=lap_s * 9.5)
    messages = [{"date": sc_start.isoformat(), "message": "SAFETY CAR DEPLOYED"},
                {"date": (sc_start + pd.Timedelta(seconds=lap_s * 1.2)).isoformat(), "message": "SAFETY CAR IN THIS LAP"}]
    monkeypatch.setattr(pilot.openf1, "session_key", lambda year, date, kind: 1 if kind == "R" else 2)
    monkeypatch.setattr(pilot.openf1, "reference_lap", lambda key, unit: (lap_tel(seed=1), None))
    monkeypatch.setattr(pilot.openf1, "race_laps", lambda key: laps)
    monkeypatch.setattr(pilot.openf1, "get", lambda endpoint, *f: messages if endpoint == "race_control" else [])
    monkeypatch.setattr(pilot.openf1, "drivers", lambda key: pd.DataFrame(
        [{"driver_number": n, "name_acronym": a, "team_name": t} for n, (a, t) in CARS.items()]))
    monkeypatch.setattr(pilot.openf1, "driver_race", lambda key, acronym: tel[acronym])
    monkeypatch.setattr(pilot, "results", lambda year, date: pd.DataFrame(
        [{"number": n, "laps": 30, "status": "Finished"} for n in CARS]))
    dataset = pd.DataFrame([{"date": "2026-05-24", "driver": a, "lap": lap, "clips": lap % 3 == 0}
                            for a, _ in CARS.values() for lap in range(2, 31)])
    incidents = [{"id": "can-rus", "event": "Canada", "seat": "mercedes/63", "grade": "A", "in_race": True}]
    race = {"event": "Canada", "date": "2026-05-24", "role": "pilot"}
    out = pilot.run_race(race, 2026, incidents, {"can-rus": 21}, dataset)
    cars = {c["number"]: c for c in out["cars"]}
    assert set(cars) == set(CARS)
    assert not cars[63]["healthy"] and cars[16]["healthy"]
    assert out["problem_laps"] == {"can-rus": 21}
    assert any(19 <= lap <= 21 for lap in cars[63]["alarm_laps"]), cars[63]["alarm_laps"]
    assert not {10, 11}.intersection(cars[16]["laps"]) and 1 not in cars[16]["laps"]
    assert not {15, 16}.intersection(cars[44]["laps"])
    assert out["v1_rows"] and out["ph3_rows"]
    assert sum(len(c["episodes"]) for c in out["cars"] if c["healthy"]) <= 1


def test_hadjar_rule_takes_the_safety_car_after_the_vsc_he_pitted_under():
    t = lambda m: pd.Timestamp("2026-10-04 08:00", tz="UTC") + pd.Timedelta(minutes=m)  # noqa: E731
    periods = [{"kind": "SC", "start": t(52), "end": t(58)}, {"kind": "VSC", "start": t(114), "end": t(131)},
               {"kind": "SC", "start": t(116), "end": t(131)}]
    car = pd.DataFrame([{"lap": n, "pit": n == 44, "start": t(2 * n + 25), "end": t(2 * n + 27)} for n in range(40, 47)]
                       + [{"lap": 9, "pit": True, "start": t(51), "end": t(53)}])
    car = car.sort_values("lap")
    assert pilot.problem_lap("before_safety_car", 6, None, car, periods) == 44
