import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pu_health_a3_explore as ex  # noqa: E402


def _series(values):
    return [(np.arange(len(v)), np.asarray(v, float)) for v in values]


def test_independent_noise_has_no_autocorrelation_and_level_ratio_near_one():
    rng = np.random.default_rng(0)
    s = _series([rng.standard_normal(40) for _ in range(300)])
    assert abs(ex.lag1(s)) < 0.05
    assert 0.9 < ex.level_ratio(s) < 1.1


def test_a_wandering_level_shows_in_lag1_and_level_ratio():
    rng = np.random.default_rng(1)
    s = _series([np.repeat(rng.standard_normal(4), 10) + 0.5 * rng.standard_normal(40) for _ in range(200)])
    assert ex.lag1(s) > 0.5
    assert ex.level_ratio(s) > 1.3


def test_shuffling_keeps_each_car_races_values():
    s = _series([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0]])
    for (laps, x), (laps0, x0) in zip(ex.shuffled(s, 3), s):
        assert np.array_equal(laps, laps0)
        assert sorted(x) == sorted(x0)


def test_drift_is_the_mean_shift_after_the_reference_in_sigma_units():
    x = [0.0] * 5 + [0.2] * 10
    assert ex.drift(_series([x]), sigma=0.1) == [2.0]


def test_a_longer_reference_lowers_false_alarms_on_independent_noise():
    rng = np.random.default_rng(2)
    s = _series([rng.standard_normal(40) for _ in range(500)])
    assert ex.rate(s, 1.0, 8.0, 10) < ex.rate(s, 1.0, 8.0, 5)
    assert ex.smallest_h(_series([[0.0] * 30]), 1.0, 5) == 3.5


def test_coverage_detail_counts_clear_cars_cells_and_wet_stints(monkeypatch):
    laps = pd.DataFrame({"car": [1, 2, 1, 2], "lap": [2, 2, 3, 3], "clear": [True, True, True, False]})
    cells = pd.DataFrame({"car": [1, 1, 1, 2], "lap": [2, 2, 2, 2], "s": [0.0] * 4})
    bins = pd.DataFrame({"straight": [0, 0, 1, 1], "time_s": [0.3] * 4})
    stints = [{"driver_number": 4, "compound": "INTERMEDIATE", "lap_start": 1, "lap_end": None},
              {"driver_number": 4, "compound": "MEDIUM", "lap_start": 5, "lap_end": 60}]
    monkeypatch.setattr(ex.openf1, "get", lambda *a, **k: stints)
    out = ex.coverage_detail({"event": "Test", "laps": laps, "cells": cells, "bins": bins, "key": 1})
    assert out["laps_with_6_clear_cars"] == 0 and out["clear_cars_per_lap_median"] == 1.5
    assert out["bin_times_by_straight"] == {0: 2, 1: 2}
    assert out["car_laps_with_a_cell"] == 2 and out["car_laps_with_3_cells"] == 1
    assert out["wet_stints"] == [{"car": 4, "compound": "INTERMEDIATE", "lap_start": 1, "lap_end": None}]
