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


def test_lg_results_in_the_text_match_the_laps():
    runs = pd.concat(pd.read_csv(f"results/legal_calendar/{lc.slug(e)}.csv") for e in lc.circuits())
    lap, clip, ok = (runs.pivot_table(index="event", columns="cap_kw", values=k, dropna=False) for k in ("lap_s", "superclip_mj", "ok"))
    both = (ok[250] == 1) & (ok[350] == 1)
    gain, more = (lap[250] - lap[350])[both], (clip[350] - clip[250])[both]
    s = json.load(open("results/legal_calendar/summary.json"))
    assert (s["laps_ok"], s["illegal_runs"], s["C1"], s["C3"], s["calls_right"]) == (34, 0, 13, 16, 12)
    assert both.sum() == 16 and (more > 0).sum() == 13 and (gain >= -0.02).sum() == 16 and gain.min() >= -0.00205
    assert set(more.index[more < 0]) == {"China", "Singapore Grand Prix"} and list(more.index[more == 0]) == ["Monaco Grand Prix"]
    log = open("docs/research_log.md").read()
    assert f"median {gain.median():.3f} s and at most {gain.max():.3f} s (Italy)" in log and gain.idxmax() == "Italian Grand Prix"
    old = pd.read_csv("results/fia_fix_calendar_c/runs.csv").merge(runs[runs.ok], on=["event", "cap_kw"], suffixes=("_old", ""))
    slower = (old.lap_s - old.lap_s_old)[old.event != "Japan"]
    assert f"{slower.mean():.2f} s a lap slower on average without Japan" in log and f"from {slower.max():.2f} s slower to {-slower.min():.2f} s faster" in log
    assert f"{s['size_ratio']:.2f} times" in open("site/rules.html").read() and f"right at {s['calls_right']} of 16" in open("site/forecasts.html").read()
    assert "rises at 13 of them" in open("site/fia.html").read() and "(12 when judged under" in open("README.md").read()


def test_missed_laps_in_the_text_match_the_files():
    import missed_laps

    s = json.load(open("results/missed_laps/summary.json"))
    assert s == json.loads(json.dumps(missed_laps.completed()))
    assert (s["laps_found"], s["illegal_runs"], s["both_limits_solved"], s["map_solved"], s["map_below_1p5_visible"]) == (6, 0, 18, 20, 20)
    findings, log = " ".join(open("docs/findings.md").read().split()), open("docs/research_log.md").read()
    assert f"at {s['more_superclipping_under_350']} of 18 and never slower at {s['not_slower_under_350']} of 18, for information" in findings
    assert f"{s['calls_right']} of 16, for information" in findings and f"told apart at {s['map_2p5_and_3_told_apart']}" in findings
    assert f"The Dutch lap loses {s['dutch_drop_kmh']:.1f} km/h" in log and s["largest_loss_under_350_s"] < 0.002
    assert "all 20 are solved" in " ".join(open("README.md").read().split())
    lines = [json.load(open(f"results/missed_laps/{i}.json")) for i in range(6)]
    assert all(f"{r['lap_s']:.3f} s | {r['spare_kj']:.1f} kJ" in log and r["at_most_s_from_best"] <= 0.01 for r in lines)
