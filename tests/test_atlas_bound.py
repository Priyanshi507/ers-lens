import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")

import atlas_bound as ab  # noqa: E402


def laps_with_step(step):
    x = np.linspace(0, 1, 60)
    return np.array([250 + step * k * np.sin(3 * x) for k in range(9)])


def test_floor_is_zero_when_every_lap_differs_and_the_guess_when_none_does():
    assert ab.floor_mj(laps_with_step(2.0), 0.01) == 0.0
    assert ab.floor_mj(laps_with_step(0.0), 0.01) == pytest.approx(ab.GUESS_MJ)


def test_floor_of_two_equal_laps():
    v = laps_with_step(2.0)
    v[6] = v[5]
    assert ab.floor_mj(v, 0.01) == pytest.approx(np.sqrt(2 * 0.25 ** 2 / 9))


def test_floor_groups_equal_laps_that_are_not_neighbours():
    v = laps_with_step(2.0)
    v[7] = v[5]
    assert ab.floor_mj(v, 0.01) == pytest.approx(np.sqrt(2 * 0.5 ** 2 / 9))


def test_field_error_small_in_low_noise_and_near_the_guess_in_high_noise():
    rng = np.random.default_rng(0)
    who = np.repeat([f"D{i}" for i in range(10)], 40)
    laps = laps_with_step(2.0)
    quiet = ab.field_errors(rng.normal(0, 0.05, (400, 60)), who, laps)
    loud = ab.field_errors(rng.normal(0, 500.0, (400, 60)), who, laps)
    assert np.sqrt(quiet.mean()) < 0.05
    assert np.sqrt(loud.mean()) == pytest.approx(ab.GUESS_MJ, abs=0.1)


def test_shrunk_cov_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.covariance")
    e = np.random.default_rng(1).normal(size=(80, 12)) @ np.diag(np.linspace(0.5, 3, 12))
    assert np.allclose(ab.shrunk_cov(e), sk.ledoit_wolf(e, assume_centered=True)[0])


def test_clean_pairs_keeps_consecutive_green_laps_of_one_stint():
    n = 8
    laps = {"lap": list(range(1, n + 1)), "time": [95.0, 90, 90.1, 90.2, 99, 90, 90.1, 90.2],
            "stint": [1, 1, 1, 1, 1, 1, 2, 2], "status": ["1"] * n, "pin": ["None"] * n, "pout": ["None"] * n,
            "compound": ["HARD"] * n, "iacc": [True] * n}
    assert ab.clean_pairs(laps) == [(2, 3), (3, 4), (7, 8)]
    laps["status"][2] = "4"
    assert ab.clean_pairs(laps) == [(7, 8)]
