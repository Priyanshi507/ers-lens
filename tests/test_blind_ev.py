import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "scripts")

import blind_ev  # noqa: E402
from erslens.evblind import Car, G, estimate, public_quality  # noqa: E402

CAR = Car(1200.0, 1.0, 500e3, 200e3)


def steady(kmh=180.0, seconds=60.0, hz=20.0):
    t = np.arange(0.0, seconds, 1 / hz)
    return t, np.full(len(t), kmh)


def test_steady_speed_costs_drag_rolling_and_auxiliaries():
    e = estimate(CAR, *steady())
    v = 50.0
    lo = (0.5 * 1.12 * 0.9 * v**2 + 0.98 * 1200 * G * 0.010) * v / 0.94 + 1e3
    hi = (0.5 * 1.27 * 1.1 * v**2 + 1.02 * 1200 * G * 0.018) * v / 0.84 + 6e3
    assert lo * 60 / 3.6e6 < e["net_kwh"][0] < e["net_kwh"][1] < e["net_kwh"][2] < hi * 60 / 3.6e6
    assert np.allclose(e["recovered_kwh"], 0.0, atol=1e-9)


def test_braking_gives_energy_back_but_never_all_of_it():
    t = np.arange(0.0, 20.0, 0.05)
    v = np.interp(t, [0, 10, 20], [100.0, 250.0, 100.0])
    e = estimate(CAR, t, v)
    assert 0 < e["recovered_kwh"][1] < e["drawn_kwh"][1]
    kinetic = 0.5 * 1200 * ((250 / 3.6) ** 2 - (100 / 3.6) ** 2) / 3.6e6
    assert e["recovered_kwh"][2] < kinetic


def test_public_quality_is_coarse_and_barely_moves_the_answer():
    t = np.arange(0.0, 80.0, 0.05)
    v = 160 + 70 * np.sin(2 * np.pi * t / 20)
    tp, vp = public_quality(t, v)
    assert np.diff(tp).mean() == pytest.approx(1 / 3.7) and (vp == np.round(vp)).all()
    a, b = estimate(CAR, t, v)["net_kwh"][1], estimate(CAR, tp, vp)["net_kwh"][1]
    assert b == pytest.approx(a, rel=0.05)


def test_climbing_costs_energy():
    t, v = steady()
    extra = estimate(CAR, t, v, elevation_m=0.03 * 50.0 * t)["net_kwh"][1] - estimate(CAR, t, v)["net_kwh"][1]
    assert extra == pytest.approx(1200 * G * 0.03 * 50.0 * 60 / 0.89 / 3.6e6, rel=0.05)


def test_seal_then_score_reads_the_marks():
    t, v = steady(seconds=30)
    laps = pd.concat([pd.DataFrame({"lap": i, "time_s": t, "speed_kmh": v + 5 * i}) for i in range(8)])
    sealed = blind_ev.seal(laps, CAR)
    mid = {k: x["net_kwh"][1] for k, x in sealed["laps"].items()}
    m = pd.DataFrame({"lap": [int(k) for k in mid], "net_kwh": list(mid.values())})
    good = blind_ev.score(sealed, m)
    assert good["EV1"] and good["EV2"] and good["EV3"] and good["EV4"]
    bad = blind_ev.score(sealed, m.assign(net_kwh=m.net_kwh * 1.5))
    assert not bad["EV1"] and not bad["EV2"] and not bad["EV3"] and bad["EV4"]
    with pytest.raises(SystemExit):
        blind_ev.score(sealed, m.iloc[:-1])


def test_committed_check_supports_the_marks():
    import json

    s = json.loads(open("results/blind_ev/summary.json").read())
    assert s["cars"] == 300
    for k in ("net", "public"):
        assert s[k]["p90_abs_error"] <= blind_ev.MAX_ERROR and s[k]["inside_80"] >= blind_ev.MIN_COVER
