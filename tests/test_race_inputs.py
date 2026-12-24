import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import race_inputs as ri
from erslens.params import load_car_params
from erslens.track import demo_circuit


def test_corner_ratio_is_recovered_when_the_race_lap_is_shifted():
    track, car = demo_circuit(), load_car_params(ri.CAR)
    from erslens.physics import braking_envelope

    speed = np.minimum(braking_envelope(track, car), 90.0) * 0.9
    s = np.append(track.distance_m, track.length_m)
    shifted = np.roll(speed, 60)
    laps = [(s, np.append(shifted, shifted[0]), None), (s * 0.8, np.append(shifted, shifted[0]), None)]
    found = ri.lined_up(track, car, laps)
    assert len(found) == 1   # the lap that is 20% too short is left out
    ratios = ri.corner_ratios(track.v_limit_ms, found[0], 40)
    assert len(ratios) and np.allclose(ratios, 0.9, atol=0.01)


def test_push_force_of_a_known_car():
    car = load_car_params(ri.CAR)
    mass, force, s = car.mass_kg + car.fuel_kg / 2, 9000.0, np.arange(0.0, 400.0, 5.0)
    v = [45.0]
    for _ in s[1:]:
        drag = 0.5 * car.rho * car.cda_straight * v[-1] ** 2 + car.crr * mass * ri.G
        v.append(np.sqrt(v[-1] ** 2 + 2 * 5.0 * (force - drag) / mass))
    f = ri.push_newtons([(s, np.array(v), np.full(len(s), 100.0))], car)
    assert np.allclose(f[:, 1], force, rtol=0.01)


def test_inputs_cover_every_circuit_and_were_not_fitted_above_qualifying():
    x = json.loads(ri.INPUTS.read_text())["circuits"]
    assert set(x) == set(ri.EXPLORED + ri.TESTED) and not set(ri.EXPLORED) & set(ri.TESTED)
    assert all(0.8 < c["corner_ratio"] <= 1.0 and c["race_laps"] >= ri.MIN_LAPS for c in x.values())


def test_marks():
    n = len(ri.TESTED)
    real = np.where(np.arange(n) < 10, 10.0 + np.arange(n), 1.0)
    t = pd.DataFrame({"event": ri.TESTED, "tested": True, "clip_share": np.where(np.arange(n) < 10, 0.9, 0.1), "real_kmh": real,
                      **{f"{a}_ok": True for a in ri.ARMS}, "qualifying_kmh": real * 2.5, "corners_kmh": real * 1.6, "push_kmh": real * 1.3, "race_kmh": real * 1.2})
    s = ri.verdicts(t)
    assert all(s[f"RP{i}_held"] for i in range(1, 6))
    assert not ri.verdicts(t.assign(race_kmh=real * 1.6))["RP2_held"]
    assert not ri.verdicts(t.assign(race_kmh=real * 0.5))["RP2_held"]
    lost = lambda k: t.assign(race_ok=np.arange(n) >= k, race_kmh=np.where(np.arange(n) >= k, real * 1.2, np.nan))
    assert ri.verdicts(lost(1))["RP1_held"] and ri.verdicts(lost(1))["race_calls"] == n - 1
    assert not ri.verdicts(lost(2))["RP1_held"] and not ri.verdicts(lost(3))["RP4_held"]
    assert ri.verdicts(pd.concat([t, t.head(2).assign(tested=False, race_kmh=500.0)]))["races"] == n


def test_verdict_and_text_match_the_laps():
    t = ri.table()
    s, kept = ri.verdicts(t), json.loads((ri.OUT / "summary.json").read_text())
    assert {k: v for k, v in s.items() if "held" in k} == {k: v for k, v in kept.items() if "held" in k}
    assert [i for i in range(1, 6) if s[f"RP{i}_held"]] == [1, 2, 5]
    text = " ".join(open("docs/findings.md").read().split())
    ratio = s["both_error_kmh"]["race"] / s["both_error_kmh"]["qualifying"]
    assert f"| {s['race_size_ratio']:.2f}, held ({s['qualifying_size_ratio']:.2f} with qualifying corners) |" in text
    assert f"| at most 0.6 | {ratio:.2f}, **not held** |" in text
    assert f"no fewer than before ({s['qualifying_calls']}) | {s['race_calls']}, **not held** |" in text
    assert f"| 0.6 | {s['race_spearman']:.2f}, held |" in text
    log = open("docs/research_log.md").read()
    names = {"Monaco Grand Prix": "Monaco", "Italian Grand Prix": "Italy", "Spanish Grand Prix": "Spain (Madrid)"}
    for r in t[t.tested].itertuples():
        name = names.get(r.event, r.event.replace(" Grand Prix", ""))
        assert f"| {name} | {r.real_kmh:.0f} | {r.qualifying_kmh:.1f} | {r.corners_kmh:.1f} | {r.push_kmh:.1f} | {r.race_kmh:.1f} |" in log, name
    off = t.set_index("event").assign(old=lambda x: x.qualifying_kmh - x.real_kmh, new=lambda x: x.race_kmh - x.real_kmh)
    six = off.loc[["Canada", "Belgium", "Italian Grand Prix", "Azerbaijan Grand Prix", "Las Vegas Grand Prix", "Abu Dhabi Grand Prix"]]
    assert six.new.abs().max() <= 4.15 and six.old.min() > 11.5 and six.old.max() < 27.5
