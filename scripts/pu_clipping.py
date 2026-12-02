"""Real clipping by team and power unit maker (research log 2026-12-02).

    python scripts/pu_clipping.py                       # the 16 races of Y1-Y2, exploratory
    python scripts/pu_clipping.py --raceweek --year 2027  # judged race-week races; hypothesis HF

Needs the teams file from scripts/team_map.py with the same options. Writes results/pu_clipping.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
LAPS = ROOT / "results" / "multi_rebased_mid" / "R"
OUT = ROOT / "results" / "pu_clipping"
CLIP_KMH = 3.0
MIN_TEAM_LAPS = 5
MIN_RACES = 10
HF_MAKER = "Ferrari"


def load(teams_file: Path, year: int = 2026, raceweek: bool = False) -> tuple[pd.DataFrame, list]:
    if raceweek:
        import raceweek as rw

        files = [ROOT / "results" / "raceweek" / str(year) / rw.slug(r["event"]) / "real" / "R" /
                 f"{year}_{r['event'].lower().replace(' ', '_')}_R_per_lap.csv" for r in rw.judged(year, None)]
        laps = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    else:
        summary = pd.read_csv(LAPS / "race_summary.csv")
        events = set(summary.loc[summary.used, "event"])
        laps = pd.concat([pd.read_csv(f) for f in sorted(LAPS.glob("*_R_per_lap.csv"))], ignore_index=True)
        laps = laps[laps.event.isin(events)]
    teams = pd.read_csv(teams_file)
    merged = laps.merge(teams, on=["event", "driver"], how="left")
    unmatched = sorted(set(map(tuple, merged.loc[merged.team.isna(), ["event", "driver"]].to_numpy())))
    return merged.dropna(subset=["team"]), unmatched


def race_excess(laps: pd.DataFrame) -> pd.DataFrame:
    """Per race and team: clip share minus the race's clip share, teams with enough clean laps."""
    laps = laps.assign(clip=laps.flat_out_drop_kmh >= CLIP_KMH)
    race = laps.groupby("event").clip.mean().rename("race_share")
    t = laps.groupby(["event", "team"]).agg(share=("clip", "mean"), laps=("clip", "size")).reset_index()
    t = t[t.laps >= MIN_TEAM_LAPS].join(race, on="event")
    return t.assign(excess=t.share - t.race_share)


def season_excess(ex: pd.DataFrame, draws: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Mean race excess per team, with a 95% interval from resampling races."""
    wide = ex.pivot(index="event", columns="team", values="excess")
    rng = np.random.default_rng(seed)
    boots = np.array([np.nanmean(wide.to_numpy()[rng.integers(0, len(wide), len(wide))], axis=0)
                      for _ in range(draws)])
    return pd.DataFrame({"excess": wide.mean(), "lo": np.nanpercentile(boots, 2.5, axis=0),
                         "hi": np.nanpercentile(boots, 97.5, axis=0), "races": wide.notna().sum()})


def group_excess(ex: pd.DataFrame, teams: list, draws: int = 2000, seed: int = 0) -> dict:
    """Mean season excess of a group of teams, each weighted equally, with a 95% interval from resampling races."""
    wide = ex.pivot(index="event", columns="team", values="excess").reindex(columns=teams)
    rng = np.random.default_rng(seed)
    boots = [np.nanmean(np.nanmean(wide.to_numpy()[rng.integers(0, len(wide), len(wide))], axis=0))
             for _ in range(draws)]
    return {"excess": float(np.nanmean(wide.mean())), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "races": len(wide)}


def between_spread(values: np.ndarray, groups: list[np.ndarray]) -> float:
    grand = values.mean()
    return float(sum(len(g) * (values[g].mean() - grand) ** 2 for g in groups))


def partitions(n: int, sizes: list[int]):
    """Every way to split range(n) into groups of these sizes; groups of equal size are unordered."""
    def rec(left, k, prev_first):
        if k == len(sizes):
            yield []
            return
        same = k > 0 and sizes[k] == sizes[k - 1]
        for c in combinations(left, sizes[k]):
            if same and c[0] < prev_first:
                continue
            rest = [i for i in left if i not in c]
            for tail in rec(rest, k + 1, c[0]):
                yield [np.array(c)] + tail
    yield from rec(list(range(n)), 0, -1)


def maker_test(team_ex: pd.Series, maker_of: dict) -> dict:
    teams = list(team_ex.index)
    values = team_ex.to_numpy(float)
    by_maker = {}
    for i, t in enumerate(teams):
        by_maker.setdefault(maker_of[t], []).append(i)
    order = sorted(by_maker, key=lambda m: -len(by_maker[m]))
    observed = between_spread(values, [np.array(by_maker[m]) for m in order])
    stats = np.array([between_spread(values, g) for g in partitions(len(values), [len(by_maker[m]) for m in order])])
    return {"spread": observed, "relabellings": len(stats), "p": float(np.mean(stats >= observed - 1e-12))}


def main():
    from team_map import teams_path

    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--raceweek", action="store_true")
    args = ap.parse_args()
    teams_file = teams_path(args.year, args.raceweek)
    out = teams_file.parent
    laps, unmatched = load(teams_file, args.year, args.raceweek)
    ex = race_excess(laps)
    team = season_excess(ex)
    maker_of = laps.drop_duplicates("team").set_index("team").maker.to_dict()
    names = laps.drop_duplicates("team").set_index("team").team_name.to_dict()
    team = team.assign(maker=team.index.map(maker_of), name=team.index.map(names)).sort_values("excess")
    makers = team.groupby("maker").agg(excess=("excess", "mean"), teams=("excess", "size")).sort_values("excess")
    summary = {"races": int(ex.event.nunique()), "laps": len(laps), "unmatched": [list(u) for u in unmatched]}
    if args.raceweek:
        hf = group_excess(ex, [t for t in team.index if maker_of[t] == HF_MAKER])
        verdict = ("too few races to judge" if hf["races"] < MIN_RACES
                   else "held" if hf["lo"] > 0 else "not held")
        summary["HF"] = {**hf, "maker": HF_MAKER, "verdict": verdict}
        print(f"HF: {HF_MAKER}-powered teams {hf['excess']:+.3f} (95% {hf['lo']:+.3f} to {hf['hi']:+.3f}) "
              f"over {hf['races']} races: {verdict}")
    else:
        summary = {**maker_test(team.excess, maker_of), **summary}
        print(f"maker beyond team: spread {summary['spread']:.4f}, p = {summary['p']:.3f} "
              f"over {summary['relabellings']} relabellings")
    out.mkdir(parents=True, exist_ok=True)
    ex.to_csv(out / "race_team_excess.csv", index=False)
    team.to_csv(out / "team_excess.csv")
    makers.to_csv(out / "maker_excess.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(team.round(3).to_string())
    print(makers.round(3).to_string())
    if unmatched:
        print(f"left out, no team: {unmatched}")


if __name__ == "__main__":
    main()
