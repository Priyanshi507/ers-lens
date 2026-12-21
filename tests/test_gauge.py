import itertools

import numpy as np
import pytest

from erslens import gauge as g


def test_transition_rows_sum_to_one_and_ends_keep_the_lost_move():
    T = g.transition_matrix()
    assert np.allclose(T.sum(axis=1), 1.0)
    assert T[0, 0] == pytest.approx(0.8) and T[-1, -1] == pytest.approx(0.8)
    assert T[4, 4] == pytest.approx(0.6) and T[4, 3] == pytest.approx(0.2) and T[4, 6] == 0.0


def test_forward_backward_matches_brute_force():
    rng = np.random.default_rng(0)
    S, n = 3, 4
    T = g.transition_matrix(S)
    logB = rng.normal(size=(n, S))
    prior = np.full(S, 1 / S)
    gamma, xi, ll = g.forward_backward(logB, T, prior)
    joint = {}
    for seq in itertools.product(range(S), repeat=n):
        p = prior[seq[0]] * np.exp(logB[0, seq[0]])
        for t in range(1, n):
            p *= T[seq[t - 1], seq[t]] * np.exp(logB[t, seq[t]])
        joint[seq] = p
    z = sum(joint.values())
    assert ll == pytest.approx(np.log(z))
    for t in range(n):
        for s in range(S):
            assert gamma[t, s] == pytest.approx(sum(p for q, p in joint.items() if q[t] == s) / z)
    assert xi[1, 0, 2] == pytest.approx(sum(p for q, p in joint.items() if q[1] == 0 and q[2] == 2) / z)


def planted(sensitivity, n_cars=4, n_laps=50, noise=0.5, seed=1):
    rng = np.random.default_rng(seed)
    S, K = len(g.LEVELS_J), 3
    F = np.zeros((S, K, 2))
    F[:, :, 0] = 300.0 + sensitivity * np.arange(S)[:, None]
    F[:, :, 1] = 8.0 - 0.5 * sensitivity * np.arange(S)[:, None]
    T = g.transition_matrix()
    Y, truth, offsets = {}, {}, {}
    for c in range(n_cars):
        s = [int(rng.integers(S))]
        for _ in range(n_laps - 1):
            s.append(int(rng.choice(S, p=T[s[-1]])))
        off = rng.normal(0, 3, size=(K, 2))
        y = F[s] + off[None] + rng.normal(0, noise, size=(n_laps, K, 2))
        y[0] = np.nan
        y[rng.random(n_laps) < 0.1] = np.nan
        Y[c], truth[c], offsets[c] = y, np.array(s), off
    return F, Y, truth, offsets


def saturating(F, truth, offsets, noise=0.5, seed=1):
    """Charge above 2 MJ (level 4) adds no top speed and removes no drop; below it, both change."""
    s = np.arange(F.shape[0])
    F[:, :, 0] = 300.0 + 3.0 * np.minimum(s, 4)[:, None]
    F[:, :, 1] = 2.0 + 3.0 * np.maximum(0, 4 - s)[:, None]
    rng = np.random.default_rng(seed)
    Y = {c: F[truth[c]] + offsets[c][None] + rng.normal(0, noise, size=(len(truth[c]), *F.shape[1:]))
         for c in truth}
    for y in Y.values():
        y[0] = np.nan
    return F, Y


def test_even_response_recovers_laps_relative_to_each_other_but_not_absolute_charge():
    F, Y, truth, _ = planted(sensitivity=2.0)
    fit = g.fit(Y, F)
    T, prior = g.transition_matrix(), np.full(F.shape[0], 1 / F.shape[0])
    for c, y in Y.items():
        best = max(fit.modes[c], key=lambda m: m[0])[2]
        gamma, _, _ = g.forward_backward(g._emission_loglik(y, F, best, fit.sigma), T, prior)
        diff = np.argmax(gamma, axis=1)[1:] - truth[c][1:]
        assert np.mean(diff == np.bincount(diff - diff.min()).argmax() + diff.min()) > 0.8
    assert np.mean([fit.gamma[c].max(axis=1).mean() for c in Y]) < 0.75
    assert np.all(fit.sigma < 0.8)


def test_saturating_response_pins_charge_only_for_cars_that_cross_the_bend():
    F, _, truth, offsets = planted(sensitivity=2.0)
    F, Y = saturating(F, truth, offsets)
    fit = g.fit(Y, F)
    for c in Y:
        hit = np.mean(np.argmax(fit.gamma[c], axis=1)[1:] == truth[c][1:])
        if truth[c].min() < 4 < truth[c].max():
            assert hit > 0.6
        elif truth[c].min() >= 4:
            assert fit.gamma[c].max(axis=1).mean() < 0.5


def test_fuel_features_read_full_half_and_no_fuel_laps():
    S, K = 3, 2
    F_mid = np.zeros((S, K, 2))
    F_start, F_end = F_mid - 4.0, F_mid + 4.0
    F = g.fuel_features(F_start, F_mid, F_end, n_laps=4, fuel_kg=70.0)
    assert F.shape == (4, S, K, 2)
    assert np.allclose(F[:, 0, 0, 0], [-4.0, -2.0, 0.0, 2.0])


def test_fuel_trend_is_absorbed_when_modelled():
    F, _, truth, offsets = planted(sensitivity=2.0)
    F, _ = saturating(F, truth, offsets)
    n = len(truth[0])
    Fl = g.fuel_features(F - 6.0, F, F + 6.0, n, 70.0)
    rng = np.random.default_rng(2)
    Y = {c: Fl[np.arange(n), truth[c]] + offsets[c][None] + rng.normal(0, 0.5, size=(n, *F.shape[1:]))
         for c in truth}
    for y in Y.values():
        y[0] = np.nan
    hit = lambda fit: np.mean([np.mean(np.argmax(fit.gamma[c], 1)[1:] == truth[c][1:]) for c in Y
                               if truth[c].min() < 4 < truth[c].max()])
    assert hit(g.fit(Y, Fl)) > 0.6
    assert hit(g.fit(Y, Fl)) > hit(g.fit(Y, F)) + 0.1


def test_flat_solver_features_leave_the_posterior_wide():
    F, Y, _, _ = planted(sensitivity=0.0)
    fit = g.fit(Y, F)
    assert max(fit.gamma[c].max() for c in Y) < 0.3


def test_straights_the_solver_cannot_read_are_dropped():
    F, _, truth, offsets = planted(sensitivity=2.0)
    F, Y = saturating(F, truth, offsets)
    F[:, 1, :] = np.nan
    fit = g.fit(Y, F)
    assert np.isfinite(fit.loglik)
    assert all(np.allclose(fit.gamma[c].sum(axis=1), 1.0) for c in Y)
    assert all(np.allclose(fit.offset[c][1], 0.0) for c in Y)


def test_window_features_read_top_and_end_speed_from_speed_alone():
    d = np.arange(0.0, 1000.0, 10.0)
    v = np.concatenate([np.linspace(200, 320, 60), np.linspace(318, 300, 20), np.linspace(290, 120, 20)])
    got, why = g.window_features(d, v, 0.0, 790.0)
    assert why == "ok" and got[0] == pytest.approx(320.0) and got[1] == pytest.approx(300.0)


def test_window_features_refuse_gaps_and_frozen_speed():
    d = np.arange(0.0, 1000.0, 10.0)
    v = np.linspace(200.0, 320.0, 100)
    keep = (d < 300) | (d > 400)
    assert g.window_features(d[keep], v[keep], 0.0, 790.0) == (None, "telemetry_gap")
    assert g.window_features(d, v, 0.0, 1100.0) == (None, "telemetry_gap")
    rpm = 9000.0 + np.arange(100) % 7
    stale = v.copy()
    stale[20:24] = 250.0
    assert g.window_features(d, stale, 0.0, 790.0, rpm=rpm) == (None, "stale_speed")
    assert g.window_features(d, stale, 0.0, 790.0)[1] == "ok"
    plateau = v.copy()
    plateau[60:80] = 320.0
    assert g.window_features(d, plateau, 0.0, 790.0, rpm=rpm)[1] == "ok"
    record = rpm.copy()
    record[60:80] = 9003.0
    assert g.window_features(d, plateau, 0.0, 790.0, rpm=record) == (None, "frozen_record")
    assert g.window_features(d[:3], v[:3], 0.0, 20.0) == (None, "too_few_samples")


def test_level_features_shape_and_missing_windows():
    d = np.arange(0.0, 1000.0, 10.0)
    speed = np.tile(np.linspace(200.0, 320.0, 100), (3, 1)) + np.arange(3)[:, None]
    F = g.level_features(d, speed, [(0.0, 500.0), (2000.0, 2500.0)])
    assert F.shape == (3, 2, 2) and np.isnan(F[:, 1]).all()
    assert np.allclose(np.diff(F[:, 0, 0]), 1.0)


@pytest.mark.parametrize("lap,d,expected", [
    (5, 600.0, (4, 5, 0.1)),        # after the slowest point: this lap's level onward
    (5, 100.0, (3, 4, 0.6)),        # before it: still the previous solver lap
    (1, 100.0, (0, 0, 0.6)),        # race start, before the first slowest point
    (10, 600.0, (9, 9, 0.1)),       # last lap: no next level
])
def test_lap_position(lap, d, expected):
    a, b, u = g.lap_position(lap, d, n_laps=10, d_slow_m=500.0, length_m=1000.0)
    assert (a, b) == expected[:2] and u == pytest.approx(expected[2])


def test_reading_samples_mix_level_shape_and_lap_drift():
    S, n = len(g.LEVELS_J), 3
    gamma = np.zeros((n, S))
    gamma[:, 4] = 1.0
    xi = np.zeros((n - 1, S, S))
    xi[:, 4, 6] = 1.0
    d = np.array([0.0, 1000.0])
    charge = np.tile(g.LEVELS_J[:, None], (1, 2)) + np.array([0.0, 0.0])
    values, w = g.reading_samples(gamma, xi, lap=2, d_m=750.0, charge_j=charge, distance_m=d,
                                  d_slow_m=500.0, length_m=1000.0)
    assert w.sum() == pytest.approx(1.0)
    est = g.weighted_quantile(values, w, 0.5)
    assert est == pytest.approx(g.LEVELS_J[4] + 0.25 * (g.LEVELS_J[6] - g.LEVELS_J[4]))


def test_weighted_quantile():
    v = np.array([3.0, 1.0, 2.0])
    w = np.array([0.2, 0.5, 0.3])
    assert g.weighted_quantile(v, w, 0.5) == 1.0
    assert g.weighted_quantile(v, w, 0.6) == 2.0
    assert g.weighted_quantile(v, w, 1.0) == 3.0


def test_equal_runs_finds_only_long_runs():
    v = np.array([1, 1, 1, 2, 3, 3, 3, 3, 4], float)
    assert g.equal_runs(v, 3) == [(0, 2), (4, 7)]
    assert g.equal_runs(v, 5) == []


def test_locate_point_finds_where_a_timing_speed_was_taken():
    rng = np.random.default_rng(3)
    d = np.arange(0.0, 2000.0, 15.0)
    laps, values = [], []
    for _ in range(40):
        top = rng.uniform(300, 330)
        v = np.where(d < 1200, 150 + (top - 150) * d / 1200, top - (d - 1200) * 0.2)
        laps.append((d + rng.uniform(-5, 5), v + rng.normal(0, 0.5, d.size)))
        values.append(np.interp(900.0, d, v) + rng.normal(0, 0.5))
    where, miss = g.locate_point(laps, np.array(values), np.arange(0.0, 2000.0, 5.0))
    assert abs(where - 900.0) <= 15.0 and miss < 1.5


def test_point_features_read_the_solver_speed_at_each_point():
    d = np.arange(0.0, 1000.0, 10.0)
    v = np.vstack([d / 10, d / 5])
    F = g.point_features(d, v, np.array([100.0, 505.0]))
    assert F.shape == (2, 2, 2) and np.isnan(F[..., 1]).all()
    assert np.allclose(F[:, :, 0], [[10.0, 50.5], [20.0, 101.0]])


def test_a_lap_is_placed_by_its_car_data_only_near_the_reference_length():
    assert g.length_ok(5390.0, 5406.0) and not g.length_ok(4961.0, 4341.0)


def test_seconds_into_scales_the_reference_lap_share():
    d = np.array([0.0, 1000.0, 2000.0])
    t = np.array([0.0, 20.0, 40.0])
    assert g.seconds_into(d, t, 1000.0, 44.0) == 22.0


def test_fuel_scale_multiplies_only_the_fuel_effect():
    F_mid = np.zeros((3, 2, 2))
    F = g.fuel_features(F_mid - 4.0, F_mid, F_mid + 4.0, n_laps=4, fuel_kg=70.0, scale=3.0)
    assert np.allclose(F[:, 0, 0, 0], [-12.0, -6.0, 0.0, 6.0])


def test_recovery_is_high_when_features_respond_and_near_zero_when_flat():
    F, _, truth, _ = planted(sensitivity=4.0, n_cars=3, n_laps=30)
    n = 30
    Fl = np.broadcast_to(F, (n, *F.shape)).copy()
    seen = np.ones((3, n, *F.shape[1:]), bool)
    sigma = np.full(F.shape[1:], 1.0)
    good = g.recovery(Fl, sigma, seen, n_rep=2)
    flat = g.recovery(np.zeros_like(Fl), sigma, seen, n_rep=2)
    assert good["spearman"][0] > 0.6 and good["coverage_80"][0] > 0.6
    assert abs(flat["spearman"][0]) < 0.3 and flat["width_80_mj"][0] > 2.0
