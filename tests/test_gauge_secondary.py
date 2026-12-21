import sys

import numpy as np

sys.path.insert(0, "scripts")
import gauge_secondary as gs2  # noqa: E402


def test_rank_error_is_zero_for_the_same_order_and_largest_when_reversed():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(gs2.rank_error(a, a * 25), 0.0)
    assert gs2.rank_error(a, -a).max() == 0.75


def test_s1_holds_when_wider_bands_go_with_larger_errors():
    rng = np.random.default_rng(1)
    width = rng.uniform(0.5, 3.0, 60)
    err = width / 10 + rng.normal(0, 0.02, 60)
    assert gs2.s1(width, err, n_perm=500)["held"]
    assert not gs2.s1(width, rng.permutation(err), n_perm=500)["held"]


def test_s2_holds_when_readings_near_the_ends_have_smaller_errors():
    shown = np.array([5, 10, 15, 90, 95, 50, 55, 45, 60, 40] * 3, float)
    err = np.where((shown <= 25) | (shown >= 75), 0.05, 0.4)
    out = gs2.s2(shown, err, n_perm=500)
    assert out["held"] and out["n_end"] == 15 and out["n_middle"] == 15
    assert not gs2.s2(np.full(10, 50.0), np.ones(10), n_perm=50)["held"]
