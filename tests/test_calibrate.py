import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from erslens.calibrate import fit_logistic, forecast, jackknife_plus, leave_one_out, prob, scores

sys.path.insert(0, "scripts")
import raceweek  # noqa: E402

HINDCAST = Path("results/calibrated/hindcast.csv")


def test_logistic_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 40, 30)
    y = (x + rng.normal(0, 8, 30) > 12).astype(float)
    m = sk.LogisticRegression(C=1.0, tol=1e-10, max_iter=10000).fit(x[:, None], y)
    beta = fit_logistic(x, y)
    assert np.allclose(beta, [m.intercept_[0], m.coef_[0, 0]], atol=1e-5)


def test_jackknife_plus_ranks():
    x = np.arange(16.0)
    y = 2 * x + np.array([0, 1, -1, 2, -2, 3, -3, 0, 1, -1, 2, -2, 3, -3, 0, 1.0])
    lo, hi = jackknife_plus(x, y, 7.5)
    assert lo < 15 < hi
    with pytest.raises(ValueError):
        jackknife_plus(x[:3], y[:3], 1.0)


def test_the_registered_marks_reproduce():
    s = scores(leave_one_out(pd.read_csv(HINDCAST)))
    assert s["n"] == 16 and s["covered"] == 13
    assert round(s["brier"], 4) == 0.1438 and s["brier_hard_rule"] == 0.1875
    assert s["brier"] < s["brier_base_rate"] and s["mae_kmh"] < s["mae_raw_kmh"]


def test_forecast_for_the_two_judged_races():
    h = pd.read_csv(HINDCAST)
    args = (h.model_drop_kmh, h.observed_drop_kmh, (h.clip_share >= 0.5).astype(float))
    vegas, mexico = forecast(*args, 24.11), forecast(*args, 0.86)
    assert vegas["p_clip"] > 0.5 > mexico["p_clip"]
    assert vegas["size_80_kmh"][0] <= 12.0 <= vegas["size_80_kmh"][1]
    assert mexico["size_80_kmh"][0] == 0.0
    assert 0 < prob(fit_logistic(*args[::2]), 3.0) < 1


def test_raceweek_records_the_range_and_judges_it(tmp_path, monkeypatch):
    path = tmp_path / "x.json"
    cal = raceweek.calibrated(24.11)
    assert cal["fitted_on"].startswith("16 hindcast races")
    raceweek.write_new(path, {"event": "X", "status": "predicted", "call": "clip", "calibrated": cal})
    monkeypatch.setattr(raceweek, "pred_path", lambda y, e: path)
    monkeypatch.setattr(raceweek, "ROOT", tmp_path)

    def fake_run(*args):
        out = tmp_path / args[args.index("--out") + 1] / "R"
        out.mkdir(parents=True, exist_ok=True)
        out.joinpath("race_summary.csv").write_text("event,clean_laps,clip_share,drop_kmh_median\nX,200,0.9,12.0\n")

    monkeypatch.setattr(raceweek, "run", fake_run)
    raceweek.judge(2026, "X", raceweek.datetime(2026, 12, 7, tzinfo=raceweek.timezone.utc))
    record = json.loads(path.read_text())
    assert record["right"] is True and record["inside_80"] is True
    assert "inside_80" in raceweek.JUDGEMENT_KEYS
