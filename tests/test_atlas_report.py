import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")

import atlas  # noqa: E402
import atlas_report as ar  # noqa: E402


@pytest.fixture
def toy(monkeypatch, tmp_path):
    d = np.linspace(0.0, 1000.0, 1001)
    v = np.full((9, d.size), 300.0)
    v[1:, d >= 800] -= 3.0
    v[5:, d >= 900] -= 3.0
    lap = np.array([90.0, 89.5, 89.5, 89.5, 89.5, 89.501, 89.501, 89.501, 89.501])
    np.savez(tmp_path / "toy.npz", gap_s=np.full(9, 0.002))
    monkeypatch.setattr(atlas, "ROOT", tmp_path)
    monkeypatch.setattr(atlas, "CIRCUITS", ["Toy"])
    monkeypatch.setattr(atlas, "load_levels", lambda e: {"distance_m": d, "speed_kmh": v, "lap_s": lap,
                                                         "ok": np.ones(9, bool), "source": "toy.npz"})


def test_pair_rows_tell_same_laps_from_solver_ties(toy):
    rows = ar.pair_rows("Toy")
    assert [r["visible"] for r in rows] == [True, False, False, False, True, False, False, False]
    assert rows[1]["same_lap"] and not rows[0]["same_lap"]
    assert rows[4]["within_solver_gap"] and not rows[0]["within_solver_gap"]


def test_unsure_pairs_can_be_taken_as_no_difference(toy):
    assert ar.verdict_counts(2.0) == {"P1_count": 1, "P2_count": 1}
    assert ar.verdict_counts(2.0, frozenset({("Toy", 0)})) == {"P1_count": 0, "P2_count": 1}
