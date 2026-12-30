import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from erslens.twins import car_tables, explained, find_twins, groups, read_battery

R = Path("results/twins_ved")


def commute(trips=24, hidden=False, seed=0):
    """One car on one 6 km road, a new speed profile each day; with `hidden`, an engine takes a random share of the work."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(trips):
        t = np.arange(0, 420.0)
        v = 50 + 12 * np.sin(2 * np.pi * t / 90) + rng.normal(0, 1.0)
        s = np.cumsum(v / 3.6)
        wheel = 1500 * np.gradient(v / 3.6) * v / 3.6 + 250 * v / 3.6 + 0.4 * (v / 3.6) ** 3
        share = rng.uniform(-0.5, 1.0, 5)[(t // 90).astype(int)] if hidden else np.ones_like(t)
        out.append(pd.DataFrame({"DayNum": k, "VehId": 1, "Trip": k, "Timestamp(ms)": t * 1e3, "Latitude[deg]": 42.0,
                                 "Longitude[deg]": -83.0 + s / (111_320 * np.cos(np.radians(42))), "Vehicle Speed[km/h]": v,
                                 "Engine RPM[RPM]": 1500.0 if hidden else 0.0, "OAT[DegC]": 15.0,
                                 "HV Battery Current[A]": -wheel * share / 350, "HV Battery Voltage[V]": 350.0}))
    return pd.concat(out, ignore_index=True)


def test_speed_explains_an_electric_car_but_not_a_hidden_split():
    for hidden in (False, True):
        d = commute(hidden=hidden)
        p = find_twins(car_tables(d.drop(columns=[c for c in d if "Battery" in c])), 500)
        assert len(p) > 50 and p.speed_rms_kmh.max() <= 5 and (p.rec_a != p.rec_b).all()
        p = read_battery(p, car_tables(d), 500)
        assert groups(p)["engine_used" if hidden else "battery_only"].all()
        assert explained(p) < 0.3 if hidden else explained(p) > 0.9


def test_energy_of_a_stretch_is_current_times_voltage():
    d = commute(trips=2)
    d["HV Battery Current[A]"], d["Vehicle Speed[km/h]"] = -20.0, 36.0
    p = pd.DataFrame({"rec_a": [0], "i_a": [5], "rec_b": [1], "i_b": [5]})
    x = read_battery(p, car_tables(d), 500).iloc[0]
    assert np.isclose(x.wh_km_a, 7000 * 100 / 3600 , rtol=1e-3)


def test_sealed_pairs_are_the_registered_ones():
    digest = hashlib.sha256((R / "pairs.csv").read_bytes()).hexdigest()
    assert digest in Path("docs/research_log.md").read_text()
    assert not any("wh_km" in c or "kwh" in c or "engine" in c for c in pd.read_csv(R / "pairs.csv", nrows=1))


def test_finding_16_matches_the_results():
    found = Path("docs/findings.md").read_text()
    page = " ".join(Path("README.md").read_text().split())
    r = json.loads((R / "test.json").read_text())
    v, info = {k: x["value"] for k, x in r["verdicts"].items()}, r["for_information"]
    span = {k: f"({a:.2f} to {b:.2f})" for k, (a, b) in info["interval_95"].items()}
    assert [x["verdict"] for x in r["verdicts"].values()] == ["held"] * 4 + ["not held"]
    assert f"| at least 0.85 | {v['RT1']:.2f} {span['RT1']}, **held** | {r['verdicts']['RT1']['cars']} |" in found
    assert f"| at most 0.30 | {v['RT2']:.2f} {span['RT2']}, **held** | {r['verdicts']['RT2']['cars']} |" in found
    assert v["RT3"] == 1 and "| 10 of 10, **held** | 10 |" in found and r["verdicts"]["RT3"]["cars"] == 10
    lo, hi = info["interval_95"]["RT4"]
    assert f"{v['RT4']:.1f} ({lo:.1f} to {hi:.1f}), **held**" in found
    assert f"{v['RT5']:.2f} {span['RT5']}, **not held** | {r['verdicts']['RT5']['cars']} |" in found
    on = info["engine_throughout"]
    assert f"speed explains {on['median_explained']:.2f} ({on['cars']} cars" in found
    near = info["speed_within_3_kmh"]
    assert f"({near['RT1']:.2f}, {abs(near['RT2']):.2f}, and {near['RT5']:.2f} for RT5)" in found
    assert f"speed explains {v['RT1']:.2f} of what the battery does; once the engine is used, {v['RT2']:.2f}" in page
    assert f"speed within {json.loads((R / 'figure_pair.json').read_text())['speed_rms_kmh']:.1f} km/h" in found
