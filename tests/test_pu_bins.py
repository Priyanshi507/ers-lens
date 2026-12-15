import math

import numpy as np
import pandas as pd
import pytest

from erslens import pu_bins as pb
from erslens import pu_gates as pg

T0 = pd.Timestamp("2027-03-14 05:00", tz="UTC")


def ramp_lap(accel=20.0, dt=0.25):
    """Part throttle at 140 km/h to 1000 m, then flat out from 150 km/h with speed rising accel km/h
    every second until 2200 m, then braking."""
    rows, d, t, v = [], 0.0, 0.0, 140.0
    while d < 3000:
        if d < 1000:
            v, thr, brake = 140.0, 30.0, False
        elif d < 2200:
            v, thr, brake = (150.0 if thr == 30.0 else v + accel * dt), 100.0, False
        else:
            v, thr, brake = 100.0, 0.0, True
        rows.append({"distance_m": d, "time_s": t, "speed_kmh": v, "throttle": thr, "brake": brake})
        d += v / 3.6 * dt
        t += dt
    return pd.DataFrame(rows)


def test_bins_are_ten_kmh_from_150_to_300():
    b = pb.bins()
    assert len(b) == 15 and b[0] == (150.0, 160.0) and b[-1] == (290.0, 300.0)


def test_bin_times_are_exact_on_a_linear_ramp_and_skip_bins_the_run_does_not_cover():
    df = ramp_lap()
    a = pg.lap_arrays(df, float(df["distance_m"].iloc[-1]))
    table = pd.DataFrame({"start_m": [1000.0], "end_m": [2200.0]})
    out = pb.bin_times(a, pg.runs(a, table), table, pb.bins())
    peak = a["v"][pg.runs(a, table)[0][0]:pg.runs(a, table)[0][1] + 1].max()
    got = {r["bin"]: r["time_s"] for r in out}
    assert 0 not in got
    assert set(got) == {b for b, (lo, hi) in enumerate(pb.bins()) if lo >= 160 and hi <= peak}
    assert all(t == pytest.approx(0.5, abs=1e-9) for t in got.values())


def test_bin_times_on_a_lap_without_a_run_are_empty():
    df = ramp_lap()
    a = pg.lap_arrays(df, float(df["distance_m"].iloc[-1]))
    table = pd.DataFrame({"start_m": [1000.0], "end_m": [2200.0]})
    assert pb.bin_times(a, [None], table, pb.bins()) == []


def test_cells_compare_each_car_with_the_median_of_the_others_and_need_five_of_them():
    times = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.05]
    rows = pd.DataFrame({"car": range(7), "lap": 5, "straight": 0, "bin": 3, "time_s": times})
    s = pb.cells(rows).set_index("car")["s"]
    assert s[6] == pytest.approx(math.log(1.05))
    assert s[0] == pytest.approx(0.0)
    assert pb.cells(rows.iloc[:5]).empty


def test_lap_x_is_the_median_of_at_least_three_cells():
    c = pd.DataFrame({"car": [1, 1, 1, 2, 2], "lap": 4, "s": [0.0, 0.01, 0.5, 0.02, 0.03]})
    x = pb.lap_x(c)
    assert x["car"].tolist() == [1] and x["x"].iloc[0] == pytest.approx(0.01) and x["cells"].iloc[0] == 3


def laps_table(offsets, n_laps=6, lap_s=90.0):
    rows = []
    for car, off in offsets.items():
        for n in range(1, n_laps + 1):
            rows.append({"driver_number": car, "lap_number": n, "lap_duration": lap_s,
                         "date_start": (T0 + pd.Timedelta(seconds=off + (n - 1) * lap_s)).isoformat()})
    return pd.DataFrame(rows)


def windows_of(laps):
    t = laps.assign(start=pd.to_datetime(laps["date_start"], utc=True, format="ISO8601"))
    t["end"] = t["start"] + pd.to_timedelta(t["lap_duration"], unit="s")
    return t.rename(columns={"driver_number": "car", "lap_number": "lap"})[["car", "lap", "start", "end"]]


def test_clear_laps_need_the_gap_at_three_crossings_and_lap_one_has_no_crossing():
    laps = laps_table({1: 0.0, 2: 0.5, 3: 5.5})
    cross = pb.crossings(laps)
    assert 1 not in cross["lap"].tolist() and cross["lap"].max() == 7
    enabled = [(T0, T0 + pd.Timedelta(hours=2))]
    clear = pb.clear_laps(cross, windows_of(laps), enabled)
    assert {(1, n) for n in range(3, 7)} <= clear and {(3, n) for n in range(3, 7)} <= clear
    assert not any(car == 2 for car, _ in clear)
    assert (1, 2) not in clear and (3, 2) not in clear


def test_clear_laps_include_every_lap_when_overtake_is_disabled_throughout():
    laps = laps_table({1: 0.0, 2: 0.5})
    clear = pb.clear_laps(pb.crossings(laps), windows_of(laps), enabled=[])
    assert (2, 3) in clear and (2, 1) not in clear


def test_a_gap_just_under_the_margin_is_not_clear():
    laps = laps_table({1: 0.0, 2: 1.99, 3: 10.0})
    enabled = [(T0, T0 + pd.Timedelta(hours=2))]
    clear = pb.clear_laps(pb.crossings(laps), windows_of(laps), enabled)
    assert (2, 4) not in clear and (3, 4) in clear


def test_low_grip_periods_run_to_an_end_message_or_the_session_end():
    end = T0 + pd.Timedelta(hours=2)
    msgs = [{"date": (T0 + pd.Timedelta(minutes=10)).isoformat(), "message": "LOW GRIP CONDITIONS DECLARED"},
            {"date": (T0 + pd.Timedelta(minutes=20)).isoformat(), "message": "LOW GRIP CONDITIONS NO LONGER IN FORCE"},
            {"date": (T0 + pd.Timedelta(minutes=50)).isoformat(), "message": "Low grip conditions declared"},
            {"date": (T0 + pd.Timedelta(minutes=5)).isoformat(), "message": "YELLOW IN TRACK SECTOR 4"}]
    periods, text = pb.low_grip_periods(msgs, end)
    assert periods == [(T0 + pd.Timedelta(minutes=10), T0 + pd.Timedelta(minutes=20)),
                       (T0 + pd.Timedelta(minutes=50), end)]
    assert len(text) == 3


def test_wet_laps_are_laps_where_any_car_ran_intermediates_or_wets():
    c = pd.DataFrame({"lap": [1, 2, 3, 3, 4], "compound": ["INTERMEDIATE", "MEDIUM", "wet", "HARD", None]})
    assert pb.wet_laps(c) == {1, 3}


def test_cusum_stays_quiet_on_noise_and_alarms_on_a_lasting_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 40)
    _, flags = pb.cusum(x, 0.01, 8.0)
    assert not flags.any()
    x[25:] += 0.03
    s, flags = pb.cusum(x, 0.01, 8.0)
    assert np.isnan(s[:5]).all() and flags[25:30].any() and not flags[:25].any()


def test_one_extreme_lap_cannot_raise_an_alarm_from_h_3_5():
    x = np.zeros(20)
    x[10] = 100.0
    s, flags = pb.cusum(x, 0.01, 3.5)
    assert not flags.any() and s[10] == pytest.approx(3.5)
    x[11] = 100.0
    assert pb.cusum(x, 0.01, 3.5)[1][11]


def test_cusum_resets_after_an_alarm():
    x = np.concatenate([np.zeros(5), np.full(6, 0.05)])
    s, flags = pb.cusum(x, 0.01, 3.5)
    assert flags.tolist()[5:] == [False, True, False, True, False, True]


def test_episodes_join_alarms_less_than_five_laps_apart():
    assert pb.episodes([20, 22, 26, 31, 40]) == [[20, 26], [31, 31], [40, 40]]
    assert pb.episodes([]) == []


def test_choose_h_takes_the_smallest_h_that_meets_the_target():
    quiet = [(np.arange(30), np.zeros(30))] * 99
    noisy = [(np.arange(30), np.concatenate([np.zeros(10), np.full(20, 0.06)]))]
    h, table = pb.choose_h(quiet + noisy, 0.01, target=0.02)
    assert h == 3.5 and table[0]["episodes"] == 1 and table[0]["car_races"] == 100
    h, _ = pb.choose_h(quiet[:10] + noisy, 0.01, target=0.02, grid=(3.5, 4.0))
    assert h is None


def test_c1_share_is_three_quarters_of_development_rounded_down_to_five_percent():
    assert pb.c1_share(0.62) == 0.45
    assert pb.c1_share(0.80) == 0.60


def test_c1_needs_the_share_and_half_of_the_windows():
    assert pb.c1(100, 50, {"a": True, "b": False}, 0.45)["pass"]
    assert not pb.c1(100, 40, {"a": True}, 0.45)["pass"]
    assert not pb.c1(100, 50, {"a": True, "b": False, "c": False}, 0.45)["pass"]


def test_binomial_interval_matches_clopper_pearson():
    lo, hi = pb.binomial_interval(0, 4)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** 0.25, abs=1e-6)
    lo, hi = pb.binomial_interval(2, 4)
    assert lo == pytest.approx(0.0676, abs=1e-4) and hi == pytest.approx(0.9324, abs=1e-4)


def test_ph1_needs_half_and_gives_no_verdict_below_four_incidents():
    problem = {"a": 30, "b": 20, "c": 40, "d": 10}
    alarms = {"a": [29], "b": [21], "c": [38], "d": []}
    out = pb.ph1(alarms, problem)
    assert out["hits"] == {"a": True, "b": False, "c": True, "d": False} and out["pass"] is True
    assert pb.ph1({"a": [30]}, {"a": 30})["pass"] is None
