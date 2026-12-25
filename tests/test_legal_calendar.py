import json
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import legal_calendar as lc


def test_judge_counts_a_failed_circuit_as_a_miss(tmp_path, monkeypatch):
    """Scored on the laps of the earlier run, whose counts are published: C1 17 and C3 18 of 18, 13 calls right."""
    monkeypatch.setattr(lc, "OUT", tmp_path)
    shutil.copytree("results/power_fall/on/profiles", tmp_path / "profiles")
    runs = pd.read_csv("results/power_fall/on/runs.csv").assign(ok=True)
    for event, r in runs.groupby("event"):
        r.to_csv(tmp_path / f"{lc.slug(event)}.csv", index=False)
    s = lc.judge()
    assert (s["laps"], s["C1"], s["C3"], s["calls_right"], s["illegal_runs"]) == (36, 17, 18, 13, 0)
    assert s["LG2_held"] and s["LG3_held"] and s["LG4_held"] and round(s["spearman"], 2) == 0.68
    c1 = runs.pivot_table(index="event", columns="cap_kw", values="superclip_mj")
    lost = c1.index[c1[350] > c1[250]][0]
    failed = pd.DataFrame({"event": lost, "cap_kw": [250.0, 350.0], "ok": [True, False], "lap_s": [80.0, np.nan], "superclip_mj": [1.0, np.nan]})
    failed.to_csv(tmp_path / f"{lc.slug(lost)}.csv", index=False)
    s = lc.judge()
    assert (s["C1"], s["C3"], s["laps_ok"]) == (16, 17, 35)


def test_corner_charge_in_the_log_matches_the_measurement():
    cars = json.load(open("results/broadcast_corners.json"))["cars"]
    log = open("docs/research_log.md").read()
    for car in cars.values():
        most = car["braking_most_mj"].values()
        assert f"{min(most):.2f} to {max(most):.2f} MJ" in log and f"{car['gain_mj']:.2f} MJ ({car['gain_kw']} kW)" in log
        assert car["gain_mj"] > 5 * max(most) and max(car["model_gain_mj"].values()) < car["gain_mj"]


def test_each_lap_is_solved_under_the_limit_it_is_named_after():
    """Until 2026-12-25 the race's own limit replaced it, and both laps of a circuit were the same."""
    for event in lc.circuits():
        low, high = (lc.car_under(event, cap).superclip_max_w for cap in lc.BOTH_RULES_W)
        assert low < high, event


def test_calls_and_ranks_in_the_log_match_the_laps():
    t = pd.read_csv("results/legal_calendar/drops.csv")
    right = t.ok & ((t.model_drop_kmh >= lc.CLIP_KMH) == (t.clip_share >= lc.REAL_CLIP))
    rho = t[t.ok].model_drop_kmh.rank().corr(t[t.ok].observed_drop_kmh.rank())
    size = (t.model_drop_kmh / t.observed_drop_kmh)[t.ok & (t.clip_share >= lc.REAL_CLIP)].median()
    log = open("docs/research_log.md").read()
    assert f"{right.sum()} of 16 calls right" in log and f"Spearman {rho:.2f}" in log and f"median ratio {size:.2f}" in log
