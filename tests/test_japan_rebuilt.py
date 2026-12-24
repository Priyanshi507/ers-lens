import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, "scripts")

import japan_rebuilt as jr  # noqa: E402


@pytest.fixture
def recorded(tmp_path):
    """The recorded solves laid out as a new run: nothing may change."""
    for name, old in (("race", jr.RACE), ("forecast", jr.FORECAST[0])):
        (tmp_path / name / "profiles").mkdir(parents=True)
        for e in (jr.CHECK, jr.REDONE):
            for p in (old / "profiles").glob(f"{e}_*.npz"):
                shutil.copy(p, tmp_path / name / "profiles")
        runs = pd.read_csv(old / "runs.csv")
        runs[runs.event.isin([jr.CHECK, jr.REDONE])].to_csv(tmp_path / name / "runs.csv", index=False)
    return tmp_path


@pytest.fixture
def recorded_rest(recorded):
    folders = {**jr.REST, "forecast_lc": "forecast_2027_lc_a"}
    for name, old in folders.items():
        old = Path("results") / old
        (recorded / "rest" / name / "profiles").mkdir(parents=True)
        for e in (jr.CHECK, jr.REDONE):
            for p in (old / "profiles").glob(f"{e}_*.npz"):
                shutil.copy(p, recorded / "rest" / name / "profiles")
        runs = pd.read_csv(old / "runs.csv")
        runs[runs.event.isin([jr.CHECK, jr.REDONE])].to_csv(recorded / "rest" / name / "runs.csv", index=False)
    return recorded


def test_recorded_solves_pass_the_check_and_change_nothing(recorded):
    assert jr.check(recorded) == {"max_lap_difference_s": 0.0, "max_drop_difference_kmh": 0.0, "passed": True}
    out = jr.compare(recorded)
    assert out["hindcast"]["recorded"] == out["hindcast"]["rebuilt"]
    assert out["forecast"]["recorded"] == out["forecast"]["rebuilt"]


def test_the_recorded_side_repeats_the_published_numbers(recorded):
    out = jr.compare(recorded)
    h = out["hindcast"]["recorded"]
    assert round(h["Y1_spearman"], 2) == 0.58 and (h["Y2_agree"], h["races"]) == (13, 16)
    assert len(out["forecast"]["recorded"]["less"]) == 14 and not out["forecast"]["recorded"]["more"]


def test_a_shifted_check_lap_blocks_the_comparison(recorded):
    p = recorded / "race" / "runs.csv"
    runs = pd.read_csv(p)
    runs.loc[runs.event == jr.CHECK, "lap_s"] += 0.02
    runs.to_csv(p, index=False)
    assert not jr.check(recorded)["passed"]


def test_only_japan_is_replaced(recorded):
    p = recorded / "race" / "profiles"
    shutil.copy(p / "China_original_250.npz", p / "Japan_original_250.npz")
    out = jr.compare(recorded)["hindcast"]
    assert out["rebuilt"]["japan_model_drop_kmh"] != out["recorded"]["japan_model_drop_kmh"]
    assert out["rebuilt"]["japan_real_drop_kmh"] == out["recorded"]["japan_real_drop_kmh"]


def test_the_tree_of_recorded_solves_gives_the_papers_numbers(recorded_rest, tmp_path):
    from paper_numbers import numbers

    assert jr.check_rest(recorded_rest / "rest")["passed"]
    root = jr.tree(tmp_path / "tree", recorded_rest)
    new, old = numbers(root), numbers()
    assert new.keys() == old.keys()
    for k in old:
        assert new[k] == pytest.approx(old[k]), k


def test_the_tree_covers_every_folder_with_japan_that_the_paper_uses(recorded_rest, tmp_path):
    root = jr.tree(tmp_path / "tree", recorded_rest)
    for name in jr.REST.values():
        runs = pd.read_csv(root / name / "runs.csv")
        assert len(runs) == len(pd.read_csv(Path("results") / name / "runs.csv")), name
        assert (runs.event == jr.REDONE).any(), name


def test_committed_result_matches_the_readme():
    import json

    s = json.loads(Path("results/japan_rebuilt/summary.json").read_text())
    readme = " ".join(Path("docs/findings.md").read_text().split())
    h = s["hindcast"]["rebuilt"]
    assert s["check"]["passed"] and s["forecast"]["rebuilt"]["japan"]["direction"] == "less"
    assert f"{h['japan_model_drop_kmh']:.1f} km/h against {h['japan_real_drop_kmh']:.1f} in real laps" in readme
    assert f"the ranking {h['Y1_spearman']:.2f}" in readme and h["Y2_agree"] == 13


def test_readme_totals_and_price_come_from_the_rebuilt_runs(tmp_path):
    from paper_numbers import numbers

    root = jr.tree(tmp_path / "tree")
    n = numbers(root)
    readme = " ".join(Path("docs/findings.md").read_text().split())
    assert "%.1f to %.1f MJ of lift-and-coast" % n["coast_mj"] in readme
    assert "%.1f to %.1f MJ of super-clipping" % n["superclip_mj"] in readme
    assert (n["LC2"]["k"], n["LC2"]["n"]) == (17, 17)
    price = pd.read_csv(root / "energy_price_85/runs.csv").set_index("event").price_s_per_mj[jr.REDONE]
    assert f"about {price:.2f} s a lap at Japan" in readme
    assert jr.check_rest(jr.NEW / "rest")["passed"]


def test_conformal_intervals_on_the_rebuilt_track():
    import conformal

    pred = pd.read_csv(jr.NEW / "rest/surrogate/conformal_predictions.csv")
    assert len(pred) == 180 and conformal.verdicts(pred) == {"CP1": (0.906, True), "CP2": (4.22, True)}
