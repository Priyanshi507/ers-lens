import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "scripts")
import team_persistence as tp  # noqa: E402


def synthetic(persistent: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    habit = {f"t{i}": rng.normal(0, 0.08) for i in range(11)}
    order = [f"R{k:02d}" for k in range(16)]
    rows = [{"event": e, "team": t, "excess": (h if persistent else 0) + rng.normal(0, 0.04)}
            for e in order for t, h in habit.items()]
    return pd.DataFrame(rows), order


def test_forecast_uses_only_earlier_races_and_shrinks():
    ex = pd.DataFrame({"event": ["A", "B", "C", "D"], "team": ["t"] * 4, "excess": [0.3, 0.3, 0.3, 9.0]})
    f = tp.forecasts(ex, ["A", "B", "C", "D"])
    assert len(f) == 1 and f.forecast.iloc[0] == pytest.approx(0.9 / 6) and f.past_races.iloc[0] == 3


def test_a_habit_is_found_and_noise_is_not():
    s = tp.scores(tp.forecasts(*synthetic(True)))
    assert s["TP1"]["held"] and s["TP2"]["held"] and s["races"] == 13
    n = tp.scores(tp.forecasts(*synthetic(False)))
    assert not n["TP2"]["held"]


def test_a_race_with_no_variation_breaks_the_registered_interval_and_is_reported():
    ex, order = synthetic(True)
    ex.loc[ex.event == order[10], "excess"] = 0.0
    s = tp.scores(tp.forecasts(ex, order))
    assert not s["TP2"]["held"] and np.isnan(s["TP2"]["lo"])
    d = s["TP2_undefined_races_left_out_after_the_run"]
    assert d["left_out"] == [order[10]] and d["races"] == 12 and d["would_hold"]
