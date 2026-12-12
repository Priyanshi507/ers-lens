import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pu_health_funnel as funnel  # noqa: E402
from test_pu_health_pilot import CARS, fake_race, lap_tel  # noqa: E402


def test_funnel_counts_shrink_step_by_step(monkeypatch):
    laps, tel = fake_race()
    o = funnel.openf1
    monkeypatch.setattr(o, "session_key", lambda year, date, kind: 1 if kind == "R" else 2)
    monkeypatch.setattr(o, "reference_lap", lambda key, unit: (lap_tel(seed=1), None))
    monkeypatch.setattr(o, "race_laps", lambda key: laps)
    monkeypatch.setattr(o, "get", lambda endpoint, *f: [])
    monkeypatch.setattr(o, "drivers", lambda key: pd.DataFrame(
        [{"driver_number": n, "name_acronym": a, "team_name": t} for n, (a, t) in CARS.items()]))
    monkeypatch.setattr(o, "driver_race", lambda key, acronym: tel[acronym])
    f = funnel.race_funnel({"event": "Canada", "date": "2026-05-24"}, 2026)
    c = f["count"]
    steps = [c["laps"], c["green"], c["clean"], c["clean_with_a_band"], c["with_own_reference"], c["detector"]]
    assert steps == sorted(steps, reverse=True) and steps[-1] > 0, c
    assert sum(n for (_, why), n in f["reasons"].items()) == c["clean"] * len(f["bands"])
