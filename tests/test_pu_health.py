import numpy as np
import pandas as pd
import pytest

from erslens import pu_health as ph


def reference_lap(length=5000.0, ds=5.0):
    d = np.arange(0.0, length + ds, ds)
    v = np.full(len(d), 120.0)
    thr = np.full(len(d), 40.0)
    main = (d >= 1000) & (d < 2200)
    v[main] = 150 + (d[main] - 1000) * 0.15
    thr[main] = 100
    short = (d >= 3000) & (d < 3300)
    thr[short] = 100
    wrap = (d >= 4600) | (d < 300)
    thr[wrap] = 100
    return pd.DataFrame({"distance_m": d, "speed_kmh": v, "throttle": thr})


def lap_table(speed_kmh, length=5000.0, dt=0.1, throttle=100.0, brake=False, gear=8, rpm_per_kmh=40.0):
    v = np.asarray(speed_kmh, dtype=float)
    d = np.cumsum(v / 3.6 * dt)
    d -= d[0]
    n = len(v)
    return pd.DataFrame({"time_s": np.arange(n) * dt, "distance_m": d, "speed_kmh": v,
                         "throttle": np.broadcast_to(throttle, n).astype(float),
                         "brake": np.broadcast_to(brake, n).astype(bool),
                         "gear": np.full(n, gear), "rpm": v * rpm_per_kmh})


def test_bands_keep_long_straights_that_do_not_cross_the_line_and_stop_at_280():
    b = ph.bands(reference_lap())
    assert len(b) == 1
    assert b["start_m"].iloc[0] == pytest.approx(1000, abs=5)
    assert b["end_m"].iloc[0] == pytest.approx(1000 + (280 - 150) / 0.15, abs=10)


def test_band_time_matches_constant_speed_and_rejects_lifts_and_high_speed():
    band = pd.DataFrame({"start_m": [1000.0], "end_m": [1500.0]})
    lap = lap_table(np.full(2000, 200.0))
    length = lap["distance_m"].iloc[-1]
    got = ph.lap_bands(lap, band, length)
    assert got["time_s"].iloc[0] == pytest.approx(500 / (200 / 3.6), rel=1e-3)
    assert got["gear"].iloc[0] == 8 and got["ratio"].iloc[0] == pytest.approx(0.2 * 200 / 200 * 40 / 0.2)
    lifted = lap.copy()
    lifted.loc[(lifted["distance_m"] > 1200) & (lifted["distance_m"] < 1250), "throttle"] = 50.0
    assert np.isnan(ph.lap_bands(lifted, band, length)["time_s"].iloc[0])
    fast = lap_table(np.full(2000, 295.0))
    assert np.isnan(ph.lap_bands(fast, band, fast["distance_m"].iloc[-1])["time_s"].iloc[0])


def test_own_reference_uses_only_earlier_usable_laps():
    x = pd.Series([1.0, 2, 3, 4, 5, 6, 100, 7])
    ok = pd.Series([True] * 6 + [False, True])
    got = ph.own_reference(x, ok, n=5)
    assert got.iloc[:5].isna().all()
    assert got.iloc[5] == 6 - 3 and got.iloc[6] == 100 - 4 and got.iloc[7] == 7 - 4


def test_teammate_difference_cancels_what_both_cars_share():
    laps = pd.Index(range(2, 20), name="lap")
    shared = np.sin(np.arange(len(laps)))
    a = pd.DataFrame({0: shared + 10, 1: shared + 20}, index=laps)
    b = pd.DataFrame({0: shared + 10.5, 1: shared + 19}, index=laps)
    ok = pd.Series(True, index=laps)
    s1a = a.apply(lambda c: ph.own_reference(c, ok))
    s1b = b.apply(lambda c: ph.own_reference(c, ok))
    out = ph.pair_signals(s1a, pd.Series(0.0, index=laps), s1b)
    assert out["s2"].abs().max() == pytest.approx(0, abs=1e-12)
    assert (out["n_bands"] == 2).all()


def test_car_signals_reads_rpm_ratio_against_the_same_gear():
    rows = []
    for lap in range(1, 12):
        for band in range(2):
            rows.append({"lap": lap, "band": band, "time_s": 5.0, "gear": 8, "ratio": 2.0 if lap < 11 else 2.2})
    s1, s3 = ph.car_signals(pd.DataFrame(rows), pd.Series(True, index=range(1, 12)))
    assert s1.loc[11].tolist() == [0.0, 0.0]
    assert s3.loc[11] == pytest.approx(0.2 / 2.2)


def noise(n, seed, sd=0.05):
    return np.random.default_rng(seed).normal(0, sd, n)


def test_detector_flags_a_car_that_gets_slower_within_three_laps():
    for seed in range(10):
        x = noise(50, seed)
        x[30:] += 0.5
        hits = np.flatnonzero(ph.alarms(x))
        assert len(hits) and 30 <= hits[0] <= 32, seed


def test_detector_ignores_a_car_that_gets_faster_and_stays_quiet_on_noise():
    quiet = sum(len(ph.episodes(ph.alarms(noise(70, seed)))) for seed in range(20))
    assert quiet <= 2
    x = noise(50, 1)
    x[30:] -= 0.5
    assert not ph.alarms(x).any()


def test_recent_change_probability_sums_short_segments():
    p = ph.bocpd(np.r_[noise(30, 3), noise(3, 4) + 1.0])
    assert p[2:30].max() < 0.5 and p[30] > 0.5 and p[31] > 0.5 and p[32] < 0.5
    assert np.all((p >= 0) & (p <= 1 + 1e-9))


def test_episodes_merge_consecutive_alarms():
    assert ph.episodes(np.array([0, 1, 1, 0, 0, 1, 0, 1], bool)) == [(1, 2), (5, 5), (7, 7)]


def test_isolation_forest_scores_an_outlier_above_the_cloud():
    X = np.random.default_rng(0).normal(0, 1, (200, 3))
    forest = ph.IsolationForest(seed=1).fit(X)
    assert forest.score(np.array([6.0, 6, 6]))[0] > forest.score(X).max()
    flags = ph.forest_flags(np.vstack([X[:40], [[8.0, 8, 8]]]), seed=2)
    assert flags[-1] and flags[:40].sum() <= 2


def test_neutral_periods_and_lap_overlap():
    t = lambda m: pd.Timestamp("2026-05-24 18:00", tz="UTC") + pd.Timedelta(minutes=m)  # noqa: E731
    msgs = [{"date": t(10), "message": "VIRTUAL SAFETY CAR DEPLOYED"},
            {"date": t(12), "message": "VIRTUAL SAFETY CAR ENDING"},
            {"date": t(20), "message": "SAFETY CAR DEPLOYED"},
            {"date": t(26), "message": "SAFETY CAR IN THIS LAP"},
            {"date": t(40), "flag": "RED", "message": "RED FLAG"}]
    got = ph.neutral_periods(msgs, t(90))
    assert [(p["kind"], p["start"], p["end"]) for p in got] == [
        ("VSC", t(10), t(12)), ("SC", t(20), t(26)), ("RED", t(40), t(90))]
    assert ph.overlaps(t(25), t(27), got) and not ph.overlaps(t(13), t(19), got)
    assert not ph.overlaps(t(11), t(11.5), got, kinds=("SC",))


def test_neutral_periods_read_the_2026_feed_wording():
    t = lambda m: pd.Timestamp("2026-10-04 09:00", tz="UTC") + pd.Timedelta(minutes=m)  # noqa: E731
    msgs = [{"date": t(0), "category": "SafetyCar", "message": "VSC DEPLOYED"},
            {"date": t(1), "category": "Flag", "flag": "CLEAR", "scope": "Sector", "message": "CLEAR IN TRACK SECTOR 3"},
            {"date": t(5), "category": "SafetyCar", "message": "SAFETY CAR DEPLOYED"},
            {"date": t(18), "category": "SafetyCar", "message": "SAFETY CAR IN THIS LAP"},
            {"date": t(30), "category": "SafetyCar", "message": "VSC DEPLOYED"},
            {"date": t(32), "category": "SafetyCar", "message": "VSC ENDING"}]
    got = [(p["kind"], p["start"], p["end"]) for p in ph.neutral_periods(msgs, t(60))]
    assert got == [("VSC", t(0), t(18)), ("SC", t(5), t(18)), ("VSC", t(30), t(32))]


def test_v1_compares_each_cars_last_five_laps_with_the_rest():
    rows = pd.DataFrame({"car": [1] * 20, "lap": range(2, 22), "rejected": [False] * 14 + [True] + [False] * 5})
    got = ph.v1(rows)
    assert got["late_laps"] == 5 and got["late_rate"] == 0 and got["pass"]
    rows["rejected"] = [False] * 14 + [True] + [False] * 3 + [True, True]
    got = ph.v1(rows)
    assert got["late_rate"] == 0.4 and got["other_rate"] == pytest.approx(1 / 15) and not got["pass"]


def test_predictions():
    got = ph.ph1({"a": [28], "b": [10], "c": [44, 45]}, {"a": 30, "b": 30, "c": 45, "d": 12, "e": None})
    assert got["hits"] == {"a": True, "b": False, "c": True, "d": False, "e": False} and got["pass"]
    assert ph.ph2({"x": 1, "y": 0})["pass"] and not ph.ph2({"x": 2})["pass"]
    laps = pd.DataFrame({"both_clip": [True] * 10 + [False] * 10, "alarm": [True] + [False] * 19})
    assert not ph.ph3(laps)["pass"]
    laps["alarm"] = [False] * 20
    assert ph.ph3(laps)["pass"]
