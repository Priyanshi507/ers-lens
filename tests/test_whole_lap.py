"""The independent whole-lap check: its lap must replay in the simulator, whatever its quality."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

import jax.numpy as jnp  # noqa: E402

import erslens.optimal as opt  # noqa: E402
from erslens.params import load_car_params  # noqa: E402
from erslens.track import demo_circuit  # noqa: E402
from erslens.whole_lap import improve  # noqa: E402

CAR = load_car_params(Path(__file__).resolve().parents[1] / "configs" / "car_2026.yaml").with_(superclip_max_w=250e3)


def test_the_independent_lap_is_a_lap_of_the_same_car():
    car = opt.dp_car(CAR)
    track = opt.start_at_slowest_point(demo_circuit(), car)
    c = opt._Compiled(track, car, opt.grid_with(car, 1.0, 81), True)
    sol, _ = opt._attempt(c, car, track, 2e6, 0.0)
    lap = improve(track, car, sol.out, 2e6)
    out = {k: np.asarray(a) for k, a in c.replay(jnp.asarray(lap["cmd_w"]), 2e6).items()}
    assert lap["converged"]
    assert out["dt"].sum() == pytest.approx(lap["lap_s"], abs=0.02)
    assert np.abs(out["v"] - lap["v"]).max() * 3.6 < 2.0
    assert abs(lap["lap_s"] - sol.lap_time_sim_s) < 0.2
