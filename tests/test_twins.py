import hashlib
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
