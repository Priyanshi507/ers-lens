import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "scripts")
from erslens.optimal import Grid, compiled, default_grid, dp_car, solve, start_at_slowest_point
from erslens.params import electrical_limits, load_car_params
from erslens.power_fall import FREE_W, CompiledLegal, _interp3, illegal_falls
from erslens.physics import mguk_cap_kmh
from erslens.strategy import END_SHORT_J
from erslens.track import Track, demo_circuit

needs_compiler = pytest.mark.skipif(not any(map(shutil.which, ("c++", "g++", "clang++"))), reason="no C++ compiler")
CAR = load_car_params("configs/car_2026.yaml").with_(superclip_max_w=350e3)


def small_grid(car) -> Grid:
    return Grid(np.arange(5.0, 101.0, 1.0), np.linspace(0.0, car.es_capacity_j, 21), default_grid(car).cmd_w)


def solved(rate):
    car = CAR.with_(power_fall_w_per_s=rate)
    return solve(demo_circuit(), car, grid=small_grid(car), soc0_fracs=(0.5,), max_bisect=6)


@needs_compiler
@pytest.mark.parametrize("corners", [False, True])
def test_kernel_matches_the_simulator_step(corners):
    car = dp_car(CAR.with_(power_fall_w_per_s=100e3, engine_charges_in_corners=corners))
    c = CompiledLegal(start_at_slowest_point(demo_circuit(), car), car, small_grid(car), True)
    rng = np.random.default_rng(0)
    shape = (len(c.grid.v_ms), len(c.grid.soc_j), len(c.w))
    price = 2e-7
    table = np.add.outer(np.add.outer(np.linspace(30, 0, shape[0]), np.cos(np.linspace(0, 7, shape[1]))), np.sin(c.w / 9e4))
    env, straight, cap = c.env, c.straight, c.cap
    c.rows = np.array([shape[0]])
    for point in rng.choice(len(env), 6, replace=False):
        c.env, c.straight, c.cap = env[[point]], straight[[point]], cap[[point]]
        values = [None]
        c._cpu(values, table, price)
        for iv, i_s, il in zip(*(rng.integers(0, n, 40) for n in shape)):
            _, v, s, e, dt, held, short = (np.asarray(a) for a in c.outcomes(
                c.grid.v_ms[iv], c.grid.soc_j[i_s], c.w[il], c.grid.cmd_w, env[point], straight[point], cap[point]))
            want = (dt + price * e + 1e-5 * short + _interp3(table, c.grid, c.w, v, s, held)).min()
            # other levels' ramp commands are also open to this state in the kernel, so it can only do as well or better
            assert values[0][iv, i_s, il] <= want + 1e-4


@needs_compiler
def test_rows_above_the_corner_limit_are_never_needed():
    car = dp_car(CAR.with_(power_fall_w_per_s=100e3))
    c = CompiledLegal(start_at_slowest_point(demo_circuit(), car), car, small_grid(car), True)
    short = c.forward(*c.backward(2e6, 0.0), 2e6, 0.0)
    c.rows = np.full(len(c.env), len(c.grid.v_ms))
    full = c.forward(*c.backward(2e6, 0.0), 2e6, 0.0)
    assert np.array_equal(short[0], full[0]) and short[1] == full[1]


@needs_compiler
def test_an_unreachable_limit_reproduces_the_solver_without_the_rule(monkeypatch):
    import erslens.power_fall as pf

    monkeypatch.setattr(pf, "FINISH_S_PER_J", 1e-3)
    free, off = solved(1e12), solved(float("inf"))
    assert free.lap_time_dp_s == pytest.approx(off.lap_time_dp_s, abs=1e-6)
    assert free.lap_time_sim_s == pytest.approx(off.lap_time_sim_s, abs=0.02)


@needs_compiler
def test_the_rule_is_obeyed_and_never_helps():
    off, slow = solved(float("inf")), solved(50e3)
    assert illegal_falls(off.track, CAR, off.out, 50e3)["illegal_runs"] > 0
    assert illegal_falls(slow.track, CAR, slow.out, 50e3)["illegal_runs"] == 0
    assert slow.lap_time_dp_s > off.lap_time_dp_s


def test_the_limits_are_electrical_power_as_written():
    """C5.2.7: 350 kW either way; C5.2.8: 1800 - 5v kW below 340 km/h and 6900 - 20v above."""
    car = electrical_limits(CAR)
    for kmh, kw in ((200, 350), (290, 350), (310, 250), (340, 100), (344, 20)):
        assert float(mguk_cap_kmh(kmh, car)) / car.eta_deploy == pytest.approx(kw * 1e3)
    assert car.harvest_cap_w * car.eta_harvest == pytest.approx(350e3)
    assert car.superclip_max_w * car.eta_harvest == pytest.approx(350e3)
    cmd = default_grid(car).cmd_w
    assert cmd[-1] == car.mguk_power_w and cmd[0] == -car.harvest_cap_w
    assert np.array_equal(default_grid(CAR).cmd_w[4:], np.arange(0.0, 350e3 + 1, 25e3))


@needs_compiler
def test_a_lap_does_not_carry_spare_charge_to_the_line():
    s = solved(100e3)
    assert -END_SHORT_J <= s.soc_end_j - s.soc0_j < 0.1e6


def test_search_meets_the_budget_and_the_starting_charge():
    from types import SimpleNamespace as N

    from erslens.power_fall import balance_and_budget

    tried = []

    def attempt(price, end):
        tried.append(price)
        left = 3e11 * (end - 6e-7) + 2e11 * (price - 2e-7)
        return N(lap_time_sim_s=80 + price * 1e5, soc0_j=2e6, soc_end_j=2e6 + left, price=price), 9e6 * np.exp(-price / 1e-6)

    free = balance_and_budget(attempt, 1e7, 0.0, 5e-7)
    assert free.price == 0.0 and abs(free.soc_end_j - 2e6) <= END_SHORT_J and set(tried) == {0.0}
    for start in (0.0, 1e-7, 6e-7):
        sol = balance_and_budget(attempt, 8e6, start, 5e-7)
        assert abs(sol.soc_end_j - 2e6) <= END_SHORT_J and 0.996 * 8e6 <= 9e6 * np.exp(-sol.price / 1e-6) <= 8e6
    assert balance_and_budget(lambda p, e: (N(lap_time_sim_s=80.0, soc0_j=2e6, soc_end_j=2e6), 9e6), 8e6, 0.0, 5e-7) is None
    assert balance_and_budget(lambda p, e: (N(lap_time_sim_s=80.0, soc0_j=2e6, soc_end_j=1.9e6), 7e6), 8e6, 0.0, 5e-7) is None


def test_spare_charge_is_accepted_only_within_its_worth():
    from types import SimpleNamespace as N

    from erslens.power_fall import SPARE_GAP_S, balance_and_budget, balanced

    def jumping(price, end):
        left = 39e3 if end > 2.1e-7 else -19e3   # the Netherlands: no end price lands in between
        return N(lap_time_sim_s=80 + left / 1e7, soc0_j=2e6, soc_end_j=2e6 + left, end_price_s_per_j=end), 7e6

    assert balance_and_budget(jumping, 8e6, 0.0, 5e-7) is None
    sol = balance_and_budget(jumping, 8e6, 0.0, 5e-7, spare_gap_s=SPARE_GAP_S)
    assert sol.soc_end_j - 2e6 == 39e3 and sol.end_price_s_per_j * 39e3 <= SPARE_GAP_S
    assert not balanced(N(soc0_j=2e6, soc_end_j=2.1e6, end_price_s_per_j=2e-7), SPARE_GAP_S)
    assert not balanced(N(soc0_j=2e6, soc_end_j=1.99e6, end_price_s_per_j=0.0), SPARE_GAP_S)


@needs_compiler
def test_a_lap_is_kept_only_when_two_grids_repeat_it():
    from erslens.power_fall import grids_agree, lap_ok, solve_converged

    car = electrical_limits(CAR).with_(power_fall_w_per_s=100e3, harvest_per_lap_j=1e8)
    sol, coarser = solve_converged(demo_circuit(), car, 2e6, dv=1.0, grids=(81, 161, 321))
    assert lap_ok(sol, coarser) and abs(sol.soc_end_j - 2e6) <= END_SHORT_J
    coarser.out["v"] = coarser.out["v"] + (np.arange(len(coarser.out["v"])) < 20) * 3 / 3.6
    assert not grids_agree(sol, coarser)
    assert not lap_ok(None, None)


@needs_compiler
def test_legal_atlas_from_solve_to_table(tmp_path, monkeypatch):
    import atlas
    import erslens.ingest as ingest
    import erslens.power_fall as pf

    real = pf.solve_converged
    monkeypatch.setattr(pf, "solve_converged", lambda t, c, lv, p, e: real(t, c.with_(harvest_per_lap_j=1e8), lv, p, e, dv=2.0, grids=(21, 41)))
    monkeypatch.setattr(ingest, "load_track", lambda path: demo_circuit())
    monkeypatch.setattr(atlas, "BALANCED_OUT", tmp_path)
    atlas.legal_levels("Monaco Grand Prix")
    lv = np.load(tmp_path / "monaco_grand_prix_levels.npz")
    assert lv["speed_kmh"].shape == lv["half_speed_kmh"].shape == (9, len(demo_circuit().distance_m))
    assert np.isfinite(lv["lap_s"]).all()
    monkeypatch.setattr(atlas, "load_levels", lambda e, out: {**lv, "source": "test"} if e == "Monaco Grand Prix" else None)
    assert atlas.table(tmp_path) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["with_results"] == 1 and len(s["missing"]) == 19 and not s["BM4_held"]


def test_legal_atlas_marks():
    import atlas

    row = {"solved": True, "visible_pairs": 6, "middle_pair_invisible": True, **{f"pair{i}_share": 0.5 for i in range(8)}, "pair5_share": 0.0}
    s = atlas.legal_verdicts([row] * 19 + [{**row, "solved": False}])
    assert (s["AT1_below_1p5_visible"], s["AT2_blind_2p5_to_3"], s["AT3_middle_pair_invisible"], s["solved"]) == (19, 19, 19, 19)
    assert all(s[f"AT{i}_held"] for i in range(1, 5))
    assert not atlas.legal_verdicts([{**row, "pair1_share": 0.0}] * 20)["AT1_held"]


def test_rule_off_uses_the_old_solver():
    car = dp_car(CAR)
    assert type(compiled(start_at_slowest_point(demo_circuit(), car), car, small_grid(car), True)).__name__ == "_Compiled"


def lap(power_kw, kmh=250.0):
    n = len(power_kw)
    v = np.full(n, kmh / 3.6) + np.linspace(0, 0.5, n)
    track = Track("t", np.arange(n) * 5.0, np.full(n, np.inf), np.zeros(n, bool))
    p = np.asarray(power_kw, float) * 1e3
    return track, {"v": v, "dt": 5.0 / v, "deploy": np.maximum(p, 0) * CAR.eta_deploy, "harvest": np.maximum(-p, 0) / CAR.eta_harvest}


def test_audit_reads_the_rule_as_written():
    n = 100
    dt = 5.0 / (250 / 3.6)
    cliff = np.r_[np.full(50, 300.0), np.full(50, -300.0)]
    ramp = np.maximum(300.0 - 99.0 * dt * np.arange(n), 100.0)
    ramp[ramp <= 100.0] = -300.0        # free once the legal floor is below 100 kW
    assert illegal_falls(*[lap(cliff)[0], CAR, lap(cliff)[1]], 100e3)["illegal_runs"] == 1
    track, out = lap(ramp)
    assert illegal_falls(track, CAR, out, 100e3)["illegal_runs"] == 0
    assert illegal_falls(track, CAR, out, 50e3)["illegal_runs"] == 1
    track, out = lap(cliff, kmh=200.0)  # exempt below 210 km/h
    assert illegal_falls(track, CAR, out, 100e3)["illegal_runs"] == 0


def test_published_laps_break_the_rule_and_the_readme_says_so():
    from power_fall import PUBLISHED, audit

    t = audit(PUBLISHED)
    saved = pd.read_csv("results/power_fall/audit.csv")
    assert (t.illegal_runs.to_numpy() == saved.illegal_runs.to_numpy()).all()
    r = t[t.cap_kw == 350]
    text = " ".join(Path("docs/findings.md").read_text().split())
    assert f"{r.illegal_runs.sum()} of {r.runs.sum()} full-throttle runs, at {(r.illegal_runs > 0).sum()} of {len(r)} circuits" in text


def test_judge_scores_the_written_marks(tmp_path, monkeypatch):
    import power_fall

    events = power_fall.circuits()
    rows = [{"event": e, "cap_kw": c, "lap_s": 80.0, "superclip_mj": c / 100, "converged": True} for e in events for c in (250, 350)]
    (tmp_path / "on").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "on/runs.csv", index=False)
    real = pd.DataFrame({"event": events[:16], "observed_drop_kmh": 10.0 + np.arange(16), "clip_share": 0.9})
    monkeypatch.setattr(power_fall, "table", lambda d, o: real.assign(model_drop_kmh=real.observed_drop_kmh * (1.2 if d.name == "on" else 2.0)))
    monkeypatch.setattr(power_fall, "audit", lambda d: pd.DataFrame({"illegal_runs": [0]}))
    s = power_fall.judge(tmp_path / "off", tmp_path / "on", Path("unused"))
    assert (round(s["size_ratio_before"], 6), round(s["size_ratio_after"], 6)) == (2.0, 1.2)
    assert all(s[f"PF{i}_held"] for i in range(1, 6))
    json.dumps(s)


def test_completed_map_matches_its_text():
    import atlas

    s = json.loads((atlas.RESTARTED_OUT / "summary.json").read_text())
    assert s == json.loads(json.dumps(atlas.completed_map()))
    text = " ".join(Path("docs/findings.md").read_text().split())
    assert f"{s['solved']} of 20 circuits are solved" in text
    assert f"visible at all {s['below_1p5_visible']}" in text and s["below_1p5_visible"] == s["solved"]
    assert f"look the same at {s['solved'] - s['2p5_and_3_told_apart']}" in text


def test_balanced_marks():
    import pandas as pd

    import atlas

    pairs = {f"pair{i}_share": 0.5 for i in range(8)}
    row = {"solved": True, "visible_pairs": 8, "middle_pair_invisible": False, **pairs}
    rows = [{**row, "circuit": str(i)} for i in range(20)]
    first = pd.DataFrame(rows)
    s = atlas.balanced_verdicts(rows, first)
    assert all(s[f"BM{i}_held"] for i in range(1, 5)) and s["BM3_same_as_first_run"] == 160
    unsolved = atlas.balanced_verdicts([{**r, "solved": i > 1} for i, r in enumerate(rows)], first)
    assert not unsolved["BM4_held"] and unsolved["BM3_same_as_first_run"] == 144 and not unsolved["BM3_held"]
    blind = [{**r, "pair5_share": 0.0 if i < 10 else 0.5} for i, r in enumerate(rows)]
    assert not atlas.balanced_verdicts(blind, first)["BM2_held"]
