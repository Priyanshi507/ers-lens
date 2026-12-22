import shutil
import sys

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
