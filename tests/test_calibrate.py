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


def test_adaptive_level_and_unbounded_range():
    from erslens.calibrate import adaptive_alpha, inside, size_range

    assert adaptive_alpha([]) == 0.2
    assert adaptive_alpha([1]) == pytest.approx(0.16) and adaptive_alpha([0]) == pytest.approx(0.21)
    assert adaptive_alpha([1] * 5) == pytest.approx(0.0)
    h = pd.read_csv(HINDCAST)
    assert size_range(h.model_drop_kmh, h.observed_drop_kmh, 20.0, 0.0)[1] is None
    assert inside([0.0, None], 99.0) and not inside([1.0, 5.0], 6.0)


def test_2027_refits_on_every_race_measured_before(monkeypatch):
    t = raceweek.datetime(2027, 3, 7, tzinfo=raceweek.timezone.utc)
    h = raceweek.measured_before(t)
    assert len(h) == 16 + len(raceweek.judged(None, t)) and "Las Vegas Grand Prix 2026" in set(h.event)
    assert "Qatar Grand Prix 2026" not in set(h.event)
    cal = raceweek.calibrated(24.11, 2027, t)
    assert cal["frozen"]["p_clip"] == raceweek.calibrated(24.11)["p_clip"]
    assert cal["adaptive_alpha"] == 0.2 and cal["adaptive_80_kmh"] == cal["size_80_kmh"]
    early = raceweek.calibrated(24.11, 2027, raceweek.datetime(2026, 11, 1, tzinfo=raceweek.timezone.utc))
    assert early["fitted_on"].startswith("16 races")


def test_season_marks():
    import season_score

    r = {"clipped": True, "p_clip": 0.9, "base_rate": 0.6, "majority_clip": True, "call_clip": True,
         "size_err": 2.0, "raw_err": 9.0, "inside_80": True, "inside_adaptive": True}
    miss = {**r, "clipped": False, "p_clip": 0.3, "call_clip": False, "inside_80": False}
    few = season_score.score([r, miss])
    assert set(few["marks"].values()) == {"too few races to judge"}
    s = season_score.score([r] * 8 + [miss] * 4)
    assert s["n"] == 12 and s["marks"]["S1"] == "held" and s["marks"]["S3"] == "held"
    assert s["inside_80"] == 8 and s["marks"]["S5"] == ("held" if s["p_k_or_fewer"] >= 0.05 else "not held")
    assert season_score.score([])["n"] == 0
    assert season_score.rows(2027) == [] or all("p_clip" in x for x in season_score.rows(2027))
