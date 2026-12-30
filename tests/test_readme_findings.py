"""Findings 3-6 and 8-13, the forecasts and the team comparison: each sentence below is rebuilt from the
committed result files and must appear in the README word for word (research log, 2026-12-23)."""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

sys.path.insert(0, "scripts")
README = " ".join(Path("docs/findings.md").read_text().split())
R = Path("results")
SHORT = {"Australian Grand Prix": "Australia", "Chinese Grand Prix": "China", "Japanese Grand Prix": "Japan",
         "Miami Grand Prix": "Miami", "Canadian Grand Prix": "Canada", "Austrian Grand Prix": "Austria",
         "Belgian Grand Prix": "Belgium", "United States Grand Prix": "United States", "Spanish Grand Prix": "Spain (Madrid)",
         "Italian Grand Prix": "Italy", "Bahrain Grand Prix": "Bahrain", "Barcelona Grand Prix": "Barcelona",
         "Monaco Grand Prix": "Monaco", "Azerbaijan Grand Prix": "Azerbaijan", "Singapore Grand Prix": "Singapore"}


def said(text: str):
    assert " ".join(text.split()) in README, f"README does not say: {text}"


def races(folder: str) -> pd.DataFrame:
    t = pd.read_csv(R / folder / "R/race_summary.csv")
    return t[t.used.astype(bool)]


def one_sided_p(t: pd.DataFrame) -> float:
    v, before = t.clip_frac_mean.to_numpy(), (t.period == "before").to_numpy()
    seen = v[before].mean() - v[~before].mean()
    diffs = []
    for c in itertools.combinations(range(len(v)), int(before.sum())):
        m = np.isin(np.arange(len(v)), c)
        diffs.append(v[m].mean() - v[~m].mean())
    return float(np.mean(np.array(diffs) >= seen - 1e-12))


def caps(folder: str, value: str, table: str = "runs") -> pd.DataFrame:
    return pd.read_csv(R / folder / f"{table}.csv").pivot_table(index="event", columns="cap_kw", values=value)


def test_finding_3_tables():
    swing = pd.read_csv(R / "energy/swing_per_race.csv").set_index("event").swing_kw
    for r in races("multi").itertuples():
        said(f"| {SHORT[r.event]} | {r.period} | {r.clean_laps} | {r.clip_share:.0%} | {r.clip_s_mean:.1f} s | {swing[r.event]:.0f} kW |")
    season = races("multi_season")
    new = season[~season.event.isin(races("multi").event)]
    for r in new.itertuples():
        said(f"| {SHORT[r.event]} | {r.straight_m} m | {r.clean_laps} | {r.clip_share:.0%} | {r.clip_s_mean:.1f} s |")
    said(f"held at {(new.clip_share >= 0.8).sum()} of {len(new)} measurable races")


def test_finding_3_tests():
    seven, season = races("multi"), races("multi_season")
    b, a = (seven[seven.period == p].clip_frac_mean.mean() for p in ("before", "after"))
    said(f"spent {b:.1%} of the straight losing speed at full throttle before the FIA's Miami changes and {a:.1%} after")
    said(f"races as the unit, one-sided p = {one_sided_p(seven):.2f})")
    added = pd.concat([seven[seven.event == "Australian Grand Prix"], season])
    said(f"over the {len(season)} measurable races (E2) is still not significant (one-sided p = {one_sided_p(season):.2f}; "
         f"{one_sided_p(added):.2f} with Australia")
    said(f"(Spearman {spearmanr(season.straight_m, season.clip_share)[0]:.2f} over {len(season)} races)")
    whole = races("multi_rebased_mid")
    said(f"(Spearman {spearmanr(whole.straight_m, whole.clip_share)[0]:.2f} over {len(whole)} races, R3 held)")


def test_finding_4_cleaning():
    t = pd.read_csv(R / "multi/R/race_summary.csv")
    said(f"kept **{t.clean_laps.sum():,} of {t.candidate_laps.sum():,}** candidate race laps")
    n = pd.read_csv(R / "multi/R/2026_chinese_grand_prix_R_per_lap.csv").driver.value_counts()
    assert n["GAS"] == 1
    said(f"reject all but one of Gasly's laps and keep {n['COL']} of Colapinto's")


def test_finding_5_table():
    d = json.loads((R / "ml_robustness/robustness.json").read_text())
    s = {k: pd.DataFrame([seed[k] for seed in d["per_seed"]]).mean() for k in ("E1", "E2", "E3", "E4", "T1")}
    said(f"| Identical cars | {s['E1'].rmse_mj:.3f}–{s['E2'].rmse_mj:.3f} | {s['E1'].coverage_90 * 100:.0f}–{s['E2'].coverage_90 * 100:.0f}% |")
    said(f"| {s['E3'].rmse_mj:.3f}–{s['E4'].rmse_mj:.3f} | {s['E3'].coverage_90 * 100:.0f}–{s['E4'].coverage_90 * 100:.0f}% |")
    sd = pd.DataFrame([seed["T1"] for seed in d["per_seed"]]).rmse_mj.std()
    said(f"**{s['T1'].rmse_mj:.3f} ± {sd:.3f}** | **{s['T1'].coverage_90:.0%}**")
    c = {k: v[0] for k, v in d["capacity"].items()}
    small, big = c["E4 | 40k laps, 2x256"], c["E4 | 160k laps, 3x512"]
    said(f"falls only {1 - big / small:.0%} ({small:.3f} → {big:.3f} MJ) and stays {big / c['E2 | 160k laps, 3x512']:.0f} times")


def test_finding_6_table():
    t = pd.read_csv(R / "laptime/laptime_per_race.csv")
    ok = t[t.valid.astype(bool)]
    assert len(ok) == 4
    for r in ok.itertuples():
        said(f"| {SHORT[r.event]} | {r.t_loss_median_s:.2f} s | {r.t_loss_q25_s:.2f}–{r.t_loss_q75_s:.2f} s |")


def test_finding_8_hindcast_and_gaps():
    h = pd.read_csv(R / "calibrated/hindcast.csv")
    right = ((h.model_drop_kmh >= 3) == (h["clip_share"] >= 0.5)).sum()
    said(f"clips where real cars clip at {right} of {len(h)} races")
    said(f"(Spearman {spearmanr(h.model_drop_kmh, h.observed_drop_kmh)[0]:.2f}, Y1 not held)")
    g = pd.read_csv(R / "robustness/grid.csv")
    assert (g.right > g.majority_right).all()
    said(f"the call gets {g.right.min()} to {g.right.max()} right and beats the majority call at every pair")
    gap = pd.concat([pd.read_csv(R / f / "runs.csv").optimality_gap_s.dropna() for f in (
        "strategy_rules_q_c", "strategy_q_low_c", "strategy_q_high_c", "fia_fix_calendar_c", "fia_fix_c", "sectors_c")])
    said(f"{(gap <= 0.01).sum()} of {len(gap)} solves are within 0.01 s (largest {gap.max():.3f} s)")


def test_finding_9_counts():
    f = "fia_fix_calendar_c"
    e, lap = caps(f, "superclip_mj"), caps(f, "lap_s")
    split = pd.read_csv(R / f / "location_split.csv")
    split["below_250"] = split.below_200_kmh_mj + split["200_250_kmh_mj"]
    p = {c: split.pivot_table(index="event", columns="cap_kw", values=c) for c in ("longest_straight_mj", "below_200_kmh_mj", "below_250")}
    more = {k: int((v[350] > v[250] + 1e-6).sum()) for k, v in p.items()}
    said(f"harvests more energy (C1) | **{(e[350] > e[250]).sum()} of {len(e)}, held**")
    said(f"longest straight (not predicted) | {(p['longest_straight_mj'][350] < p['longest_straight_mj'][250] - 1e-6).sum()} of 18")
    said(f"below 250 km/h (not predicted) | {more['below_250']} of 18")
    said(f"below 200 km/h (C2) | {more['below_200_kmh_mj']} of 18, **not held**")
    said(f"more than 0.02 s (C3) | **{(lap[350] - lap[250] <= 0.02).sum()} of 18, held** (United States {(lap[350] - lap[250]).max():.4f} s slower")
    gap = max(pd.read_csv(R / x / "runs.csv").optimality_gap_s.max() for x in (f, "fia_fix_c"))
    claimed = 0.013
    assert gap <= claimed < gap + 0.001
    said(f"every solve is proven within {claimed} s of the best lap")


def test_finding_10_plans():
    t = pd.read_csv(R / "race_h2/plans.csv").set_index("event")
    said(f"(Australia {-t.best_minus_simple_s['Australia']:.2f} s, Canada {-t.best_minus_simple_s['Canada']:.2f} s better)")
    said(f"{t.gain_s.between(0.1, 1.0).sum()} of 4 (Canada {t.gain_s['Canada']:.2f} s)")
    said(f"{(t.finish_level_mj == 0).sum()} of 4 (Miami ends at {t.finish_level_mj['Miami']} MJ)")
    said(f"(largest difference {t.largest_level_gap_s.max():.3f} s)")


def test_finding_11_sectors():
    t = pd.read_csv(R / "sectors_c/runs.csv").pivot_table(index="event", columns="variant", values="lap_s")
    fia, all_lap = t.fia - t.none, t.everywhere - t.none
    assert len(t) == 14 and (fia >= 0).all() and (all_lap >= fia).all() and (fia <= all_lap / 2).all()
    said(f"cost {fia.min():.3f}-{fia.max():.3f} s per lap")
    said(f"against {all_lap.min():.2f}-{all_lap.max():.2f} s for 250 kW everywhere")
    said(f"overstated the rule's cost {all_lap.sum() / fia.sum():.1f} times")


def test_finding_12_forecast():
    runs = pd.concat([pd.read_csv(R / f"forecast_2027_{k}/runs.csv") for k in "ab"])
    said(f"every one of the {len(runs)} solves is within {runs.optimality_gap_s.max():.4f} s")
    old = pd.read_csv(R / "fia_fix_calendar_c/runs.csv").query("cap_kw == 350").set_index("event").lap_s
    gain = old - runs[(runs.curve == "t300") & (runs.superclip_kw == 375)].set_index("event").lap_s
    said(f"**Held**, {(gain > 0).sum()} of {len(gain)} (up to {gain.max():.2f} s; Monaco and Hungary slower)")
    assert set(gain.index[gain <= 0]) == {"Monaco Grand Prix", "Hungarian Grand Prix"}
    n = pd.read_csv(R / "forecast_2027.csv").direction.value_counts()
    said(f"longest straight in 2027 than in 2026 at {n['less']} circuits")


def test_finding_13_real_coasting_range():
    laps = [pd.read_csv(f) for f in sorted((R / "multi_rebased_mid/R").glob("*_per_lap.csv"))]
    every = pd.concat(laps).lap_coast_events.gt(0).mean()
    share = [d.lap_coast_events.gt(0).mean() for d in laps if len(d) >= 20]
    said(f"on {every:.1%} of laps over {len(laps)} races ({min(share) * 100:.0f}-{max(share):.0%} at the {len(share)} with at least 20 clean laps)")


def test_calibration_scores():
    t = pd.read_csv(R / "calibrated/loo.csv")
    y = t.clipped.astype(float)
    said(f"Brier score {((t.p_clip - y) ** 2).mean():.3f}")
    said(f"the base rate {((t.base_rate - y) ** 2).mean():.3f}), size error {(t.size_kmh - t.observed_drop_kmh).abs().mean():.1f} km/h "
         f"against {(t.model_drop_kmh - t.observed_drop_kmh).abs().mean():.1f} for the raw model, {t.covered.sum()} of {len(t)} real drops")


def test_live_forecasts_are_all_reported():
    t = pd.read_csv("predictions/2026/scoreboard.csv").set_index("event")
    judged = t[t.right.notna()]
    said(f"{judged.right.astype(bool).sum()} of {len(judged)} judged calls right")
    a = t.loc["Abu Dhabi Grand Prix"]
    laps = json.loads(Path("predictions/2026/abu-dhabi.json").read_text())["real_clean_laps"]
    said(f"called to clip ({a.p_clip:.0%}, drop 12 km/h, 80% range 2.0-24.4) and did: {a.real_clip_share:.0%} of {laps} clean laps, "
         f"median {a.real_drop_kmh_median} km/h")
    unjudged = set(t.index[t.right.isna()])
    assert unjudged == {"Qatar Grand Prix"}


def test_team_comparison():
    t = pd.read_csv(R / "pu_clipping/team_excess.csv").set_index("team")
    s = json.loads((R / "pu_clipping/summary.json").read_text())
    said(f"(Ferrari {t.excess['ferrari'] * 100:+.1f} points, Racing Bulls {t.excess['rb'] * 100:+.1f})")
    said(f"exact test over all {s['relabellings']:,} regroupings, p = {s['p']:.2f})")
    assert (t[t.maker == "Ferrari"].excess > 0).all() and (t.maker == "Ferrari").sum() == 3


@pytest.mark.parametrize("name", ["races", "laps", "late_laps", "teams", "forecasts"])
def test_dataset_card_row_counts(name):
    n = len(pd.read_csv(R / f"dataset/{name}.csv"))
    row = next(x for x in Path("docs/dataset_card.md").read_text().splitlines() if x.startswith(f"| `{name}.csv` |"))
    assert row.endswith(f"| {n:,} |")


def test_dataset_card_sentences():
    raw = Path("docs/dataset_card.md").read_text()
    # Kaggle shows a single line break as one, so a wrapped paragraph would be cut mid-sentence there.
    assert not re.search(r"[^\n|]\n(?![\n|-])", raw.strip())
    card = " ".join(raw.split())
    r, lp, late = (pd.read_csv(R / f"dataset/{n}.csv") for n in ("races", "laps", "late_laps"))
    f = pd.read_csv(R / "dataset/forecasts.csv").set_index("event")
    assert f"in {len(r) + late.event.nunique()} of the season's 23 races ({len(lp) + len(late):,} clean laps)" in card
    assert f"`call_right` ({r.call_right.sum()} of {len(r)})" in card
    c = r[r.clipped]
    assert f"in {(c.model_drop_kmh > c.drop_kmh_median).sum()} of the {len(c)} races" in card
    hungary = lp[lp.event == "Hungarian Grand Prix"].lap
    assert f"{len(hungary)} clean laps are all from laps {hungary.min()} to {hungary.max()}" in card
    every = pd.concat([lp, late])
    short = every.lap_time_s < 0.93 * every.groupby("event").lap_time_s.transform("median")
    assert f"on {short.sum()} rows" in card and every[short].event.value_counts().to_dict() == {
        "Mexico City Grand Prix": 15, "Dutch Grand Prix": 5, "Chinese Grand Prix": 1, "Monaco Grand Prix": 1}
    a, b = every.groupby("event"), every[~short].groupby("event")
    assert (a.clips.mean() - b.clips.mean()).abs().max() <= 0.001
    assert (a.flat_out_drop_kmh.median() == b.flat_out_drop_kmh.median()).all()
    for event, g in late.groupby("event"):
        assert len(g) == f.real_clean_laps[event] and g.date.nunique() == 1
        assert abs(g.clips.mean() - f.real_clip_share[event]) < 1e-3
        assert g.flat_out_drop_kmh.median() == f.real_drop_kmh_median[event]


def test_finding_7_rows_from_the_straight_fits():
    v2, v1 = pd.read_csv(R / "straightfit_v2/fits_per_race.csv"), pd.read_csv(R / "straightfit/fits_per_race.csv")
    said(f"Not supported ({(v2.rmse_kmh_ramp < v2.rmse_kmh_step).sum()} of {len(v2)})")
    held_out = pd.read_csv(R / "straightfit_holdout/fits_per_race.csv").iloc[0]
    said(f"every later race ≥ 0.45) | Not confirmed (Italy {held_out.deploy_frac:.2f})")
    by = v1.groupby("period").harvest_kw.median()
    assert by["after"] < by["before"]
    a, b = pd.read_csv(R / "straightfit/fits_per_lap.csv"), pd.read_csv(R / "straightfit_v2/fits_per_lap.csv")
    rho = lambda t, fit: spearmanr(t[fit], t.swing_independent_kw, nan_policy="omit")[0]
    said(f"Not supported ({rho(a, 'swing_fit_kw'):.2f} → {rho(b, 'swing_fit_kw_step'):.2f})")


def test_finding_7_ambiguity_after_the_fixes():
    t = pd.read_csv(R / "laptime/laptime_per_lap.csv")
    t = t[t.measurable.astype(bool) & (t.t_loss_s > 0.05)]
    assert ((t.t_high_s - t.t_low_s) / t.t_loss_s).median() == pytest.approx(0.17, abs=0.01)


def test_finding_8_calibration_uncertainty():
    t = pd.read_csv(R / "calibration_q/fine.csv")
    errors = []
    for held in t.event.unique():
        rest = t[t.event != held].groupby(["cda", "ice_w"]).run_sq_err.sum().idxmin()
        errors.append(t[(t.event == held) & (t.cda == rest[0]) & (t.ice_w == rest[1])].lap_err_s.iloc[0])
    assert len(errors) == 4 and min(map(abs, errors)) > 0.5
    said(f"about ±{max(map(abs, errors)):.1f} s per lap")


def page(name: str) -> str:
    return " ".join(Path(f"site/{name}.html").read_text().split())


def test_site_text_matches_the_results():
    h = pd.read_csv(R / "calibrated/hindcast.csv")
    slope, start = np.polyfit(h.model_drop_kmh, h.observed_drop_kmh, 1)
    assert f"about {start:.1f} km/h plus {slope:.2f} times the model's" in page("forecasts")
    right = f"{((h.model_drop_kmh >= 3) == (h['clip_share'] >= 0.5)).sum()} of {len(h)} races"
    assert right in page("rules") and right in page("fia")


@pytest.mark.parametrize("name", ["fia", "rules", "strategy", "forecasts"])
def test_solver_pages_name_the_missing_rule(name):
    assert "C5.12.6 and C5.12.7" in page(name)


def test_power_cut_result_matches_its_files():
    s = json.loads((R / "power_fall/summary.json").read_text())
    t = pd.read_csv(R / "power_fall/drops.csv")
    clip = t[t.clip_share >= 0.5]
    for col, key in (("before_kmh", "size_ratio_before"), ("model_drop_kmh", "size_ratio_after")):
        assert (clip[col] / clip.observed_drop_kmh).median() == pytest.approx(s[key], abs=1e-3)  # drops.csv is rounded
    said(f"over the {len(clip)} races where real cars clip, the median ratio of model to real loss went from "
         f"{s['size_ratio_before']:.2f} to {s['size_ratio_after']:.2f}")
    assert s["calls_right_before"] == s["calls_right_after"]
    said(f"the calls stayed at {s['calls_right_after']} of {s['races']}")
    said(f"{s['solves'] - s['converged']} of the {s['solves']} laps missed the convergence check (PF1)")
    runs = [pd.read_csv(R / f"power_fall/{x}/runs.csv").set_index(["event", "cap_kw"]).lap_s for x in ("on", "off")]
    said(f"It costs {(runs[0] - runs[1]).mean():.2f} s a lap on average")


def test_published_atlas_marks_quoted_in_the_registration():
    t = pd.read_csv(R / "atlas/atlas.csv")
    shares = t[[f"pair{i}_share" for i in range(8)]] >= 0.05
    log = Path("docs/research_log.md").read_text()
    assert f"circuits ({shares.iloc[:, :3].all(axis=1).sum()} in the published map)" in log
    assert f"look the same at 10 or more circuits ({(~shares.pair5_share).sum()})" in log
    assert f"({(~shares.iloc[:, 2:6]).any(axis=1).sum()}; this was P2)" in log
    assert f"hidden range in MJ ({(~shares).sum().sum() / 2:g} over {len(t)} circuits" in log


def test_second_atlas_result_matches_its_files():
    s = json.loads((R / "atlas_legal/summary.json").read_text())
    t = pd.read_csv(R / "atlas_legal/atlas.csv")
    shares = t[[f"pair{i}_share" for i in range(8)]] >= 0.05
    all20 = (shares.iloc[:, :3].all(axis=1).sum(), (~shares.pair5_share).sum(), (~shares.iloc[:, 2:6]).any(axis=1).sum())
    marks = ("AT1_below_1p5_visible", "AT2_blind_2p5_to_3", "AT3_middle_pair_invisible")
    for need, key, total in zip((18, 10, 10), marks, all20):
        assert not s[key[:3] + "_held"]
        said(f"| {need} | {s[key]}, **not held** | {total} |")
    assert not s["AT4_held"]
    said(f"| 19 | {s['solved']}, **not held** | |")
    said(f"{20 - s['solved']} of 20 circuits failed the solver's own accuracy checks")
    log = Path("docs/research_log.md").read_text()
    failed = sum(int((~np.load(f)["ok"]).sum()) for f in sorted((R / "atlas_legal").glob("*_levels.npz")))
    assert f"Why {failed} laps failed" in log and f"Hidden steps: {(~shares).sum().sum()} of 160" in log
    assert f"{s['pairs_same_on_coarser_grid']} of 160 steps get the same answer" in log
