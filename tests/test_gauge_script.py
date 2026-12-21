import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "scripts")
import gauge as gs  # noqa: E402


def test_corner_distances_pick_the_nearest_reference_point():
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [20.0, 10.0]])
    d = np.array([0.0, 10.0, 20.0, 30.0])
    corners = [{"number": 1, "letter": "", "trackPosition": {"x": 11.0, "y": 1.0}},
               {"number": 2, "letter": "A", "trackPosition": {"x": 21.0, "y": 9.0}}]
    assert gs.corner_distances(xy, d, corners) == {"T1": 10.0, "T2A": 30.0}


@pytest.mark.parametrize("text,expected", [("T2", 1000.0), ("T2-T3", 1500.0), ("T3-T1", 3650.0),
                                          ("main straight", 3650.0)])
def test_location_m(text, expected):
    table = {"T1": 300.0, "T2": 1000.0, "T3": 2000.0}
    assert gs.location_m(text, table, length_m=5000.0) == pytest.approx(expected)


def test_windows_of_keeps_the_part_after_the_line_of_a_straight_that_crosses_it():
    table = pd.DataFrame({"start_m": [800.0, 4900.0], "end_m": [1500.0, 250.0]})
    assert gs.windows_of(table) == [(800.0, 1500.0), (0.0, 250.0)]


def test_nearest_interval():
    t0 = pd.Timestamp("2026-03-08T05:00:00Z")
    iv = pd.DataFrame({"date": [t0, t0 + pd.Timedelta(4, unit="s"), t0 + pd.Timedelta(8, unit="s")],
                       "interval": [0.8, np.nan, 2.0]})
    assert gs.nearest_interval(iv, t0 + pd.Timedelta(1, unit="s")) == 0.8
    assert gs.nearest_interval(iv, t0 + pd.Timedelta(5, unit="s")) == float("inf")
    assert gs.nearest_interval(iv, t0 + pd.Timedelta(20, unit="s")) is None
    assert gs.nearest_interval(iv.iloc[:0], t0) is None


def test_distance_since_straight_wraps_over_the_line():
    ends = np.array([1500.0, 4000.0])
    assert gs.distance_since_straight(2000.0, ends, 5000.0) == pytest.approx(500.0)
    assert gs.distance_since_straight(100.0, ends, 5000.0) == pytest.approx(1100.0)


def test_fit_and_score_run_end_to_end_on_made_up_files(tmp_path, monkeypatch):
    import json

    import yaml

    from erslens import gauge as g

    S, n, L = len(g.LEVELS_J), 1000, 5000.0
    d = np.linspace(0.0, L, n, endpoint=False)
    speed = np.tile(np.where((d > 1000) & (d < 2000), 200 + (d - 1000) / 10, 150.0), (S, 1))
    speed[:, (d > 1000) & (d < 2000)] += 3.0 * np.arange(S)[:, None]
    charge = np.tile(g.LEVELS_J[:, None], (1, n))
    np.savez(tmp_path / "china_levels.npz", distance_m=d, speed_kmh=speed, speed_kmh_start=speed - 2.0,
             speed_kmh_end=speed + 2.0, race_fuel_kg=70.0, charge_j=charge,
             ok=np.ones(S, bool), ok_start=np.ones(S, bool), ok_end=np.ones(S, bool),
             d_slow_m=500.0, length_m=L)
    rng = np.random.default_rng(0)
    truth = {0: rng.integers(0, S, 30), 1: rng.integers(0, S, 30)}
    top = speed[:, (d > 1000) & (d < 2000)].max(axis=1)
    Y = np.full((2, 30, 2, 2), np.nan)
    for c in (0, 1):
        Y[c, 1:, 0, 0] = top[truth[c][1:]] + rng.normal(0, 0.3, 29)
        Y[c, 1:, 0, 1] = speed[truth[c][1:], np.searchsorted(d, 1990.0)] + rng.normal(0, 0.3, 29)
        Y[c, 1:, 1, 0] = speed[truth[c][1:], np.searchsorted(d, 1500.0)] + rng.normal(0, 0.3, 29)
    np.savez(tmp_path / "china_features.npz", cars=np.array([4, 81]), drivers=np.array(["NOR", "PIA"]), Y=Y,
             windows=np.array([[1000.0, 1990.0]]), points_m=np.array([1500.0]), point_names=np.array(["st_speed"]),
             reference_length_m=L, straight_ends_m=np.array([1990.0]))
    corners = tmp_path / "corners.yaml"
    corners.write_text(yaml.safe_dump({"China": {"corners": {"T1": 300.0, "T2": 1500.0, "T3": 3000.0}}}))
    readings = tmp_path / "r.csv"
    rows = [["China", "NOR" if i % 2 else "PIA", str(5 + i), "T2", str(10 * i % 100), "percent",
             "https://www.youtube.com/watch?v=x", "1:00", "clear", ""] for i in range(16)]
    rows.append(["China", "VER", "7", "T2-T3", "50", "percent", "https://www.youtube.com/watch?v=x", "1:00",
                 "clear", ""])
    pd.DataFrame(rows, columns=["race", "driver", "lap", "location", "displayed", "unit", "source_url",
                                "video_time", "clarity", "note"]).to_csv(readings, index=False)
    monkeypatch.setattr(gs, "OUT", tmp_path)
    monkeypatch.setattr(gs, "CORNERS", corners)
    monkeypatch.setattr(gs, "refused", lambda path: None)
    gs.fit("China")
    assert gs.score(readings, n_perm=200) == 0
    result = json.loads((tmp_path / "g1.json").read_text())
    assert result["n_clear"] == 17 and set(result["spearman"]) == {"gauge", "b1", "b2"}
    assert result["races"] == ["China"]
    scored = pd.read_csv(tmp_path / "readings_scored.csv")
    assert (scored["gauge_q10_mj"] <= scored["gauge_mj"]).all() and (scored["gauge_mj"] <= scored["gauge_q90_mj"]).all()
    assert scored.loc[scored["driver"] == "VER", "gauge_mj"].iloc[0] == pytest.approx(2.0, abs=0.5)


def test_unrecorded_names_files_whose_hash_is_not_in_the_log(tmp_path):
    import hashlib

    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    log = "frozen: " + hashlib.sha256(b"one").hexdigest()
    assert gs.unrecorded([a, b, tmp_path / "c.npz"], log) == ["b.npz", "c.npz"]
