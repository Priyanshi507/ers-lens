import numpy as np
import pandas as pd
import pytest

from erslens import overtake as ot
from erslens.params import load_car_params
from erslens.physics import mguk_cap_kmh

T0 = pd.Timestamp("2026-11-01T20:00:00Z")
CAR = load_car_params("configs/car_2026.yaml")


def msg(seconds, text, flag=None):
    return {"date": (T0 + pd.Timedelta(seconds, unit="s")).isoformat(), "message": text, "flag": flag}


def test_curves_differ_only_above_290_kmh():
    over = ot.overtake_car(CAR)
    for kmh, std, ovt in [(250, 350e3, 350e3), (290, 350e3, 350e3), (300, 300e3, 350e3),
                          (337.5, 112.5e3, 350e3), (345, 0.0, 200e3), (350, 0.0, 100e3), (355, 0.0, 0.0)]:
        assert float(mguk_cap_kmh(kmh, CAR)) == pytest.approx(std)
        assert float(mguk_cap_kmh(kmh, over)) == pytest.approx(ovt)


def test_enabled_intervals_follow_race_control():
    messages = [msg(0, "GREEN LIGHT - PIT EXIT OPEN"), msg(120, "OVERTAKE ENABLED"),
                msg(600, "SAFETY CAR DEPLOYED"), msg(700, "SAFETY CAR IN THIS LAP"),
                msg(820, "OVERTAKE ENABLED"), msg(900, "CAR 44 (HAM) OVERTAKE DISABLED"),
                msg(1000, "VIRTUAL SAFETY CAR DEPLOYED"), msg(1100, "OVERTAKE ENABLED"),
                msg(1500, "RED FLAG", flag="RED")]
    got = ot.enabled_intervals(messages, end=T0 + pd.Timedelta(2000, unit="s"))
    sec = [((a - T0).total_seconds(), (b - T0).total_seconds()) for a, b in got]
    assert sec == [(120, 600), (820, 1000), (1100, 1500)]
    at = lambda s: T0 + pd.Timedelta(s, unit="s")  # noqa: E731
    assert ot.enabled_through(at(130), at(590), got) and not ot.enabled_through(at(590), at(610), got)


def test_line_time_measures_from_the_nearer_line_crossing():
    tel = pd.DataFrame({"time_s": [0.0, 10.0, 20.0], "distance_m": [0.0, 1010.0, 2020.0]})
    assert ot.line_time(tel, T0, 2000.0, 1900.0) == T0 + pd.Timedelta(20.0 - 100.0 / 101.0, unit="s")
    assert ot.line_time(tel, T0, 2000.0, 505.0) == T0 + pd.Timedelta(5.0, unit="s")


def test_gap_is_to_any_car_ahead():
    times = pd.Series([T0 + pd.Timedelta(s, unit="s") for s in (2.5, 0.0, 0.8)], index=[7, 8, 9])
    gap = ot.gaps_ahead(times)
    assert np.isnan(gap[8]) and gap[9] == pytest.approx(0.8) and gap[7] == pytest.approx(1.7)


def test_straights_join_across_the_line_and_take_the_zone_of_the_top_speed():
    d = np.arange(0.0, 4000.0, 10.0)
    throttle = np.where((d < 600) | (d >= 3500) | ((d >= 1500) & (d < 2100)), 100.0, 40.0)
    speed = np.where(d < 600, 300 + d / 20, np.where(d >= 3500, 250 + (d - 3500) / 10, 200.0))
    speed = np.where((d >= 1500) & (d < 2100), 200 + (d - 1500) / 10, speed)
    got = ot.straights(d, speed, throttle, centreline_m=4000.0 * 4000.0 / 3990.0,
                       alt_sectors=[[1400, 2200]])
    assert len(got) == 2
    main, back = got.iloc[0], got.iloc[1]
    assert main["start_m"] > 3400 and main["length_m"] == pytest.approx(1100, abs=25)
    assert main["top_m"] < 700 and main["zone"] == "overtake"
    assert back["zone"] == "alt" and back["length_m"] == pytest.approx(600, abs=25)


def test_rule_bound_is_zero_below_290_and_positive_above():
    assert ot.straight_top_kmh(150.0, 100.0, CAR, 803.0, 0.95) < 290
    assert ot.rule_bound_kmh(150.0, 100.0, CAR) == pytest.approx(0.0, abs=1e-9)
    long_ = ot.rule_bound_kmh(250.0, 1400.0, CAR)
    assert long_ > 0 and ot.rule_bound_kmh(250.0, 1400.0, CAR, cda_scale=0.9) >= long_


def test_needed_offset_matches_the_race_figures():
    assert ot.needed_offset_kmh(320.0, 1000.0) == pytest.approx(28.4, abs=0.05)
    assert ot.needed_offset_kmh(350.0, 1000.0) == pytest.approx(34.0, abs=0.05)


def test_line_crossings_recover_exact_times_from_noisy_starts():
    rng = np.random.default_rng(3)
    rows = []
    for number, offset in ((1, 0.0), (2, 0.4)):
        t, true = offset, []
        durations = 90 + rng.uniform(-1, 1, 40)
        for lap, dur in enumerate(durations, start=1):
            true.append(t)
            noise = rng.normal(0, 0.064)
            rows.append({"driver_number": number, "lap_number": lap, "true": t,
                         "date_start": (T0 + pd.Timedelta(t + noise, unit="s")).isoformat(),
                         "lap_duration": np.nan if lap == 20 else dur})
            t += dur
    laps = pd.DataFrame(rows).sample(frac=1, random_state=1)
    got = ot.line_crossings(laps)
    err = ((got - T0).dt.total_seconds() - laps["true"]).abs()
    assert err.max() < 0.05 and err.median() < 0.02

