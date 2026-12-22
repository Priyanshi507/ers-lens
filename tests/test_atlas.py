import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")

import atlas  # noqa: E402


def test_distance_weights_sum_to_one_and_follow_spacing():
    w = atlas.distance_weights(np.array([0.0, 10.0, 30.0]))
    assert w.sum() == pytest.approx(1.0)
    assert w.tolist() == pytest.approx([5 / 30, 15 / 30, 10 / 30])


def test_pair_shares_counts_distance_where_speeds_differ():
    d = np.linspace(0.0, 1000.0, 1001)
    v = np.full((9, d.size), 300.0)
    v[1, d >= 900] = 297.0            # pair 0 differs by 3 km/h over the last 10% of the lap
    v[2:, d >= 900] = 297.0
    shares = atlas.pair_shares(d, v, 2.0)
    assert shares[0] == pytest.approx(0.1, abs=0.002)
    assert np.allclose(shares[1:], 0.0)
    assert atlas.pair_shares(d, v, 4.0)[0] == 0.0


def toy_levels(ends: float, middle: float, ok=True) -> dict:
    d = np.linspace(0.0, 1000.0, 1001)
    v = np.full((9, d.size), 300.0)
    for pair, share in ((0, ends), (7, ends), (3, middle)):
        v[pair + 1:, d >= 1000 * (1 - share)] -= 3.0
    return {"distance_m": d, "speed_kmh": v, "lap_s": np.linspace(90.0, 89.5, 9),
            "ok": np.array([ok] * 9), "source": "toy"}


def test_circuit_row_ends_against_middle():
    row = atlas.circuit_row("Toy", toy_levels(ends=0.2, middle=0.0))
    assert row["visible_pairs"] == 2
    assert row["ends_above_middle"] and row["middle_pair_invisible"]
    assert row["lap_spread_s"] == pytest.approx(0.5)


def test_unsolved_circuit_counts_against_both_predictions():
    row = atlas.circuit_row("Toy", toy_levels(ends=0.2, middle=0.0, ok=False))
    assert not row["ends_above_middle"] and not row["middle_pair_invisible"]


def test_verdicts_thresholds_and_missing_circuits():
    good = atlas.circuit_row("Toy", toy_levels(ends=0.2, middle=0.0))
    v = atlas.verdicts([good] * 16)
    assert v["P1_held"] and v["P2_held"] and v["circuits"] == 20
    v = atlas.verdicts([good] * 9)
    assert not v["P1_held"] and not v["P2_held"]
