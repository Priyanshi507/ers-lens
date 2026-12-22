import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "scripts")
from erslens.optimal import Grid, compiled, default_grid, dp_car, solve, start_at_slowest_point
from erslens.params import load_car_params
from erslens.power_fall import FREE_W, CompiledLegal, _interp3, illegal_falls
from erslens.track import Track, demo_circuit

needs_compiler = pytest.mark.skipif(not any(map(shutil.which, ("c++", "g++", "clang++"))), reason="no C++ compiler")
CAR = load_car_params("configs/car_2026.yaml").with_(superclip_max_w=350e3)


def small_grid(car) -> Grid:
    return Grid(np.arange(5.0, 101.0, 1.0), np.linspace(0.0, car.es_capacity_j, 21), default_grid(car).cmd_w)


def solved(rate):
    car = CAR.with_(power_fall_w_per_s=rate)
    return solve(demo_circuit(), car, grid=small_grid(car), soc0_fracs=(0.5,), max_bisect=6)


@needs_compiler
def test_kernel_matches_the_simulator_step():
    car = dp_car(CAR.with_(power_fall_w_per_s=100e3))
    c = CompiledLegal(start_at_slowest_point(demo_circuit(), car), car, small_grid(car), True)
    rng = np.random.default_rng(0)
    shape = (len(c.grid.v_ms), len(c.grid.soc_j), len(c.w))
    price = 2e-7
    table = np.add.outer(np.add.outer(np.linspace(30, 0, shape[0]), np.cos(np.linspace(0, 7, shape[1]))), np.sin(c.w / 9e4))
    values = np.empty((1, *shape), dtype=np.float32)
    env, straight, cap = c.env, c.straight, c.cap
    for point in rng.choice(len(env), 6, replace=False):
        c.env, c.straight, c.cap = env[[point]], straight[[point]], cap[[point]]
        c._cpu(values, table, price)
        for iv, i_s, il in zip(*(rng.integers(0, n, 40) for n in shape)):
            _, v, s, e, dt, held, short = (np.asarray(a) for a in c.outcomes(
                c.grid.v_ms[iv], c.grid.soc_j[i_s], c.w[il], c.grid.cmd_w, env[point], straight[point], cap[point]))
            want = (dt + price * e + 1e-5 * short + _interp3(table, c.grid, c.w, v, s, held)).min()
            # other levels' ramp commands are also open to this state in the kernel, so it can only do as well or better
            assert values[0, iv, i_s, il] <= want + 1e-4


@needs_compiler
def test_an_unreachable_limit_reproduces_the_solver_without_the_rule():
    free, off = solved(1e12), solved(float("inf"))
    assert free.lap_time_dp_s == pytest.approx(off.lap_time_dp_s, abs=1e-6)
    assert free.lap_time_sim_s == pytest.approx(off.lap_time_sim_s, abs=0.02)


@needs_compiler
def test_the_rule_is_obeyed_and_never_helps():
    off, slow = solved(float("inf")), solved(50e3)
    assert illegal_falls(off.track, CAR, off.out, 50e3)["illegal_runs"] > 0
    assert illegal_falls(slow.track, CAR, slow.out, 50e3)["illegal_runs"] == 0
    assert slow.lap_time_dp_s > off.lap_time_dp_s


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
    text = " ".join(Path("README.md").read_text().split())
    assert f"{r.illegal_runs.sum()} of {r.runs.sum()} full-throttle runs, at {(r.illegal_runs > 0).sum()} of {len(r)} circuits" in text


def test_judge_scores_the_written_marks(tmp_path, monkeypatch):
    import power_fall

    events = list(power_fall.rates())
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
