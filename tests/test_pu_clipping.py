import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "scripts")
import pu_clipping as pu  # noqa: E402
from team_map import maker_of  # noqa: E402

MAKERS = {"Mercedes": ["mercedes", "mclaren", "williams", "alpine"], "Ferrari": ["ferrari", "haas", "cadillac"],
          "Red Bull Ford": ["red bull", "racing bulls", "rb f1"], "Honda": ["aston martin"], "Audi": ["audi", "sauber"]}


@pytest.mark.parametrize("name,maker", [("McLaren", "Mercedes"), ("Red Bull", "Red Bull Ford"),
                                        ("RB F1 Team", "Red Bull Ford"), ("Racing Bulls", "Red Bull Ford"),
                                        ("Haas F1 Team", "Ferrari"), ("Cadillac F1 Team", "Ferrari"),
                                        ("Aston Martin", "Honda"), ("Audi", "Audi"), ("Alpine F1 Team", "Mercedes"),
                                        ("Unknown", None)])
def test_maker_of(name, maker):
    assert maker_of(name, MAKERS) == maker


def test_exact_relabellings_count():
    assert sum(1 for _ in pu.partitions(11, [4, 3, 2, 1, 1])) == 69300
    assert sum(1 for _ in pu.partitions(4, [2, 2])) == 3


def test_race_excess_removes_the_circuit():
    rows = []
    for event, base in (("A", 0.0), ("B", 20.0)):
        for team, extra in (("t1", 0.0), ("t2", 5.0)):
            rows += [{"event": event, "team": team, "flat_out_drop_kmh": base + extra + (i % 2)} for i in range(10)]
    ex = pu.race_excess(pd.DataFrame(rows))
    assert ex.set_index(["event", "team"]).excess[("A", "t2")] == pytest.approx(0.5)
    assert ex.set_index(["event", "team"]).excess[("B", "t2")] == pytest.approx(0.0)


def test_grouped_teams_give_a_small_p():
    ex = pd.Series([0.2, 0.21, 0.19, 0.2, -0.1, -0.11, -0.09, 0.0, 0.01, 0.05, -0.05],
                   index=[f"t{i}" for i in range(11)])
    maker_of_team = dict(zip(ex.index, ["M"] * 4 + ["F"] * 3 + ["R"] * 2 + ["H", "A"]))
    t = pu.maker_test(ex, maker_of_team)
    assert t["relabellings"] == 69300 and t["p"] < 0.01
    shuffled = dict(zip(ex.index, ["M", "F", "R", "H", "M", "F", "R", "A", "M", "F", "M"]))
    assert pu.maker_test(ex, shuffled)["p"] > 0.2


def test_group_excess_and_paths():
    from team_map import teams_path

    ex = pd.DataFrame([{"event": e, "team": t, "excess": v} for e in "ABCDEFGHIJ"
                       for t, v in (("f1", 0.1), ("f2", 0.05), ("m1", -0.08))])
    g = pu.group_excess(ex, ["f1", "f2"])
    assert g["excess"] == pytest.approx(0.075) and g["lo"] == pytest.approx(0.075) and g["races"] == 10
    assert teams_path(2026, False).name == "teams_2026.csv"
    assert teams_path(2027, True).parts[-2:] == ("raceweek_2027", "teams.csv")


def test_robustness_default_pair_reproduces_y2():
    import robustness

    h, laps = robustness.hindcast_laps()
    drops = laps.groupby("event").flat_out_drop_kmh.apply(list).to_dict()
    j = robustness.judge(h.set_index("event").model_drop_kmh, drops, 3.0, 0.5)
    assert len(j) == 16 and int(j.right.sum()) == 13
    assert np.allclose(j.set_index("event").share.sort_index(), h.set_index("event").clip_share.sort_index())


def test_dataset_matches_the_published_numbers(tmp_path, monkeypatch):
    import export_dataset

    monkeypatch.setattr(export_dataset, "OUT", tmp_path)
    export_dataset.main()
    races = pd.read_csv(tmp_path / "races.csv")
    laps = pd.read_csv(tmp_path / "laps.csv")
    assert len(races) == 16 and int(races.call_right.sum()) == 13
    assert len(laps) == 8018 and laps.team.notna().all()
    share = laps.groupby("event").clips.mean()
    assert np.allclose(share[races.event].to_numpy(), races.clip_share.to_numpy(), atol=1e-4)
    assert races.set_index("event").wet_race["Bahrain Grand Prix"]
    import json
    meta = json.loads((tmp_path / "dataset-metadata.json").read_text())
    assert meta["isPrivate"] is False and len(meta["resources"]) == 5
    assert 6 <= len(meta["title"]) <= 50 and 20 <= len(meta["subtitle"]) <= 80
    assert meta["licenses"] == [{"name": "CC-BY-NC-SA-4.0"}] and "CC BY-NC-SA 4.0" in meta["description"]
    from PIL import Image
    assert Image.open(tmp_path / "dataset-cover-image.png").size == (560, 280)


def test_every_judged_race_has_its_laps():
    import raceweek as rw

    judged = rw.judged(2026, None)
    assert {r["event"] for r in judged} >= {"Mexico City Grand Prix", "Las Vegas Grand Prix", "Abu Dhabi Grand Prix"}
    for r in judged:
        laps = pd.read_csv(rw.per_lap_file(2026, r["event"]))
        assert set(laps.event) == {r["event"]} and len(laps) >= r["real_clean_laps"]
