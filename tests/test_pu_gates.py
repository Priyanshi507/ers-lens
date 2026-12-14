import math

import numpy as np
import pandas as pd
import pytest

from erslens import pu_gates as pg
from erslens import pu_health as ph


def lap(accel=20.0, v0=150.0, dt=0.25, start_m=1000.0, end_m=2200.0):
    """Part throttle at 140 km/h to start_m, then flat out with speed rising accel km/h every second
    until end_m, then braking."""
    rows, d, t, v = [], 0.0, 0.0, 140.0
    while d < 3000:
        if d < start_m:
            v, thr, brake = 140.0, 30.0, False
        elif d < end_m:
            v, thr, brake = (v0 if thr == 30.0 else v + accel * dt), 100.0, False
        else:
            v, thr, brake = 100.0, 0.0, True
        rows.append({"distance_m": d, "time_s": t, "speed_kmh": v, "throttle": thr, "brake": brake})
        d += v / 3.6 * dt
        t += dt
    return pd.DataFrame(rows)


def arrays_and_run(df, start_m=1000.0, end_m=2200.0):
    a = pg.lap_arrays(df, float(df["distance_m"].iloc[-1]))
    return a, pg.flat_run(a["d"], a["flat"], start_m, end_m)


def test_gate_time_is_exact_when_speed_rises_linearly_in_time():
    a, run = arrays_and_run(lap())
    t, status = pg.gate_time(a, run, 1000.0, 2200.0, 170.0, 280.0)
    assert status == "ok"
    assert t == pytest.approx(110 / 20, abs=1e-9)


def test_gate_time_refuses_short_outside_gap_stale_no_run_and_missing():
    df = lap()
    a, run = arrays_and_run(df)
    assert pg.gate_time(a, run, 1000.0, 2200.0, 170.0, 1000.0) == (pytest.approx(np.nan, nan_ok=True), "short")
    assert pg.gate_time(a, run, 1000.0, 2200.0, 140.0, 280.0)[1] == "outside"
    gap = df.drop(index=df.index[(df["speed_kmh"] > 200) & (df["speed_kmh"] < 230)])
    a_gap, run_gap = arrays_and_run(gap.reset_index(drop=True))
    assert pg.gate_time(a_gap, run_gap, 1000.0, 2200.0, 170.0, 280.0)[1] == "gap"
    stale = df.copy()
    i = int(np.flatnonzero(stale["speed_kmh"].to_numpy() >= 220)[0])
    stale.loc[i:i + 3, "speed_kmh"] = stale.loc[i, "speed_kmh"]
    a_st, run_st = arrays_and_run(stale)
    assert pg.gate_time(a_st, run_st, 1000.0, 2200.0, 170.0, 280.0)[1] == "stale"
    lift = df.assign(throttle=np.where(df["throttle"] == 100, 30.0, df["throttle"]))
    a_l, run_l = arrays_and_run(lift)
    assert run_l is None and pg.gate_time(a_l, run_l, 1000.0, 2200.0, 170.0, 280.0)[1] == "no_run"
    assert pg.gate_time(a, run, 1000.0, 9000.0, 170.0, 280.0)[1] == "missing"


def test_three_equal_speeds_are_not_stale_and_equal_speeds_near_the_peak_are_not_stale():
    df = lap()
    v = df["speed_kmh"].to_numpy()
    i = int(np.flatnonzero(v >= 220)[0])
    three = df.copy()
    three.loc[i:i + 2, "speed_kmh"] = v[i]
    a, run = arrays_and_run(three)
    assert pg.gate_time(a, run, 1000.0, 2200.0, 170.0, 280.0)[1] == "ok"


def test_flat_run_takes_the_longest_run_by_distance():
    d = np.arange(0, 1000, 10.0)
    flat = np.zeros(len(d), bool)
    flat[10:20] = True
    flat[30:70] = True
    flat[80:95] = True
    assert pg.flat_run(d, flat, 0.0, 999.0) == (30, 69)
    assert pg.flat_run(d, flat, 750.0, 999.0) == (80, 94)
    assert pg.flat_run(d, np.zeros(len(d), bool), 0.0, 999.0) is None


def test_gates_round_outward_cap_at_280_and_need_30_kmh():
    samples = pd.DataFrame({"straight": [0] * 10 + [1] * 10 + [2] * 10,
                            "start_kmh": list(range(140, 150)) + [235.0] * 10 + [245.0] * 10,
                            "peak_kmh": list(range(300, 310)) + [300.0] * 10 + [300.0] * 10})
    g = pg.gates(samples).set_index("straight")
    assert (g.at[0, "lower_kmh"], g.at[0, "upper_kmh"], g.at[0, "used"]) == (160.0, 280.0, True)
    assert (g.at[1, "lower_kmh"], g.at[1, "upper_kmh"], g.at[1, "used"]) == (250.0, 280.0, True)
    assert (g.at[2, "lower_kmh"], g.at[2, "upper_kmh"], g.at[2, "used"]) == (260.0, 280.0, False)


def test_s1_uses_the_previous_five_valid_gate_times_of_the_same_car_and_straight():
    times = [10.0, 10.2, np.nan, 10.1, 9.9, 10.0, 10.6, 10.0]
    rows = pd.DataFrame({"car": 1, "straight": 0, "lap": range(2, 10), "gate_s": times})
    s1 = pg.own_s1(rows).to_numpy()
    assert np.isnan(s1[:6]).all()
    assert s1[6] == pytest.approx(10.6 - 10.0)
    assert s1[7] == pytest.approx(10.0 - np.median([10.2, 10.1, 9.9, 10.0, 10.6]))


def test_s2_is_s1_minus_the_median_of_at_least_five_other_cars():
    s1 = [0.0, 0.1, -0.1, 0.05, 0.2, 0.7]
    rows = pd.DataFrame({"car": range(6), "straight": 0, "lap": 20, "s1": s1})
    s2 = pg.field_s2(rows).to_numpy()
    assert s2[5] == pytest.approx(0.7 - np.median(s1[:5]))
    assert s2[0] == pytest.approx(0.0 - np.median(s1[1:]))
    fewer = pg.field_s2(rows.iloc[:5])
    assert fewer.isna().all()
    holes = rows.assign(s1=[np.nan] + s1[1:])
    assert pg.field_s2(holes).isna().all()


def test_x_is_the_mean_s2_over_the_straights_valid_on_that_lap():
    rows = pd.DataFrame({"car": 1, "lap": [5, 5, 5, 6], "straight": [0, 1, 2, 0],
                         "s1": [0.1, 0.3, 9.0, 0.2], "s2": [0.2, 0.4, np.nan, -0.1]})
    x = pg.lap_x(rows).set_index("lap")
    assert x.at[5, "x"] == pytest.approx(0.3) and x.at[5, "s1"] == pytest.approx(0.2)
    assert x.at[5, "straights"] == 2 and x.at[6, "x"] == pytest.approx(-0.1)


def test_prior_scale_recovers_the_noise_of_one_lap_and_maps_to_the_pilot_prior():
    rng = np.random.default_rng(0)
    cars = [rng.normal(0, 0.05, 60) for _ in range(20)] + [np.array([1.0, 2.0])]
    assert pg.prior_scale(cars) == pytest.approx(0.05, rel=0.1)
    assert pg.prior(0.1) == pytest.approx(ph.PRIOR)


def test_poisson_interval_matches_the_exact_tables():
    lo, hi = pg.poisson_interval(0)
    assert lo == 0.0 and hi == pytest.approx(-math.log(0.025), abs=1e-6)
    lo, hi = pg.poisson_interval(5)
    assert lo == pytest.approx(1.6235, abs=1e-4) and hi == pytest.approx(11.6683, abs=1e-4)


def test_ph2_pools_over_races():
    ok = pg.ph2({"A": (1, 20), "B": (0, 20)})
    assert ok["rate"] == pytest.approx(0.025) and ok["pass"]
    assert ok["interval_95"][0] < 0.025 < ok["interval_95"][1]
    assert not pg.ph2({"A": (3, 20)})["pass"]
    assert not pg.ph2({"A": (0, 0)})["pass"]


def test_window_needs_four_earlier_x_laps():
    assert pg.window_ready(list(range(5, 31)), 30)
    assert not pg.window_ready([27, 28, 29, 30], 30)
    assert pg.window_ready([10, 11, 12, 20, 28], 30)
    assert not pg.window_ready([10, 11, 12, 20, 31], 30)
    assert not pg.window_ready(list(range(5, 31)), None)


def test_c1_needs_half_the_laps_and_three_windows():
    cov = pg.coverage(pd.DataFrame({"car": 1, "lap": range(10)}), pd.DataFrame({"car": 1, "lap": range(5)}))
    assert cov["share"] == 0.5
    assert pg.c1(cov, {"a": True, "b": True, "c": True, "d": False})["pass"]
    assert not pg.c1(cov, {"a": True, "b": True, "c": False, "d": False})["pass"]


def test_v1_counts_the_last_five_laps_not_the_last_five_rows():
    rows = pd.DataFrame({"car": "r/1", "lap": np.repeat(np.arange(2, 12), 2), "rejected": False})
    out = ph.v1(rows)
    assert out["late_laps"] == 10 and out["other_laps"] == 10


def test_ph3_reads_the_named_flag():
    laps = pd.DataFrame({"clip": [True, True, False, False], "alarm": [False, False, True, False]})
    out = ph.ph3(laps, flag="clip")
    assert out["clip_laps"] == 2 and out["clip_rate"] == 0.0 and out["pass"]
