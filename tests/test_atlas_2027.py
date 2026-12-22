import sys

import numpy as np

sys.path.insert(0, "scripts")

import atlas  # noqa: E402
import atlas_2027 as a27  # noqa: E402


def rows(n_wider, n_low, n_solved=20):
    return [{"circuit": str(i), "curve": c, "solved": i < n_solved, "blind_2026_mj": 1.0,
             "blind_2027_mj": 1.5 if i < n_wider else 1.0, "low_visible": i < n_low}
            for c in a27.CURVES for i in range(20)]


def test_blind_width_counts_half_megajoule_steps():
    assert a27.blind_mj(np.array([0.2, 0.0, 0.049, 0.05])) == 1.0


def test_verdict_thresholds():
    v = a27.verdicts(rows(12, 18))
    assert v["B1_held"] and v["B2_held"]
    v = a27.verdicts(rows(11, 17))
    assert not v["B1_held"] and not v["B2_held"]


def test_both_curves_must_pass_and_unsolved_circuits_count_against():
    r = rows(12, 18)
    r[0]["solved"] = False
    v = a27.verdicts(r)
    assert not v["B1_held"] and not v["B2_held"]
    assert v["none"]["B1_blind_wider"] == 12


def test_levels_sit_on_the_charge_grid():
    grid = np.linspace(0, a27.LEVELS_J[-1], a27.N_SOC)
    assert all(np.isclose(grid, lv).any() for lv in a27.LEVELS_J)
    assert np.isclose(np.diff(atlas.g.LEVELS_J)[0], a27.STEP_MJ * 1e6)


def test_only_the_rules_differ_from_the_2026_atlas_car():
    from dataclasses import asdict

    from erslens.params import load_car_params
    from erslens.strategy import race_rules

    old = asdict(race_rules(load_car_params(atlas.CAR), "China"))
    new = asdict(a27.atlas_car_2027("China", "t280"))
    assert {k for k in old if old[k] != new[k]} == {
        "ice_power_w", "mguk_power_w", "deploy_max_w", "es_capacity_j", "superclip_max_w", "taper_a1_w"}
    assert new["es_capacity_j"] == a27.LEVELS_J[-1]
    assert new["deploy_max_w"] == 300e3 and new["mguk_power_w"] == 375e3
    assert new["ice_power_w"] == old["ice_power_w"] * 1.05
