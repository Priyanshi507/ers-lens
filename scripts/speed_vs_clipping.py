"""Do teams that are faster through the qualifying speed trap clip more in the race? SP1, SP2
(research log 2026-12-02).

    python scripts/speed_vs_clipping.py

Needs results/speed/traps_2026.csv (scripts/speed_traps.py) and results/pu_clipping.
Writes results/speed: pairs.csv, teams.csv, summary.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).parents[1]
R = ROOT / "results"
OUT = R / "speed"
MIN_DRIVERS = 10
HF_MAKER = "Ferrari"


def centred_team_speed(traps: pd.DataFrame, teams: pd.DataFrame, column: str) -> pd.DataFrame:
    """Per event and team: median of its drivers' readings minus the median over all drivers."""
    t = traps.merge(teams[["event", "driver", "team"]], on=["event", "driver"]).dropna(subset=[column])
    counts = t.groupby("event").driver.nunique()
    t = t[t.event.isin(counts[counts >= MIN_DRIVERS].index)]
    field = t.groupby("event")[column].median().rename("field")
    team = t.groupby(["event", "team"])[column].median().rename("team_speed").reset_index().join(field, on="event")
    return team.assign(speed_excess=team.team_speed - team.field)[["event", "team", "speed_excess"]]


def spearman_perm(x, y, draws: int = 100_000, seed: int = 0) -> tuple[float, float]:
    """Spearman correlation and one-sided permutation p for a positive correlation."""
    rho = float(spearmanr(x, y).statistic)
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(draws)])
    return rho, float((np.sum(perm >= rho - 1e-12) + 1) / (draws + 1))


def spearman_race_boot(pairs: pd.DataFrame, draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rho = float(spearmanr(pairs.speed_excess, pairs.excess).statistic)
    events = pairs.event.unique()
    groups = {e: g for e, g in pairs.groupby("event")}
    rng = np.random.default_rng(seed)
    boots = [spearmanr(*pd.concat([groups[e] for e in rng.choice(events, len(events))])[["speed_excess", "excess"]]
                       .to_numpy().T).statistic for _ in range(draws)]
    return rho, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def analyse(traps, teams, clip, column="quali_trap_kmh", draws=100_000) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    pairs = clip.merge(centred_team_speed(traps, teams, column), on=["event", "team"])
    season = pairs.groupby("team")[["speed_excess", "excess"]].mean()
    rho1, p1 = spearman_perm(season.speed_excess, season.excess, draws)
    rho2, lo2, hi2 = spearman_race_boot(pairs)
    b, a = np.polyfit(season.speed_excess, season.excess, 1)
    maker = teams.drop_duplicates("team").set_index("team").maker
    season = season.assign(maker=maker.reindex(season.index), remainder=season.excess - (a + b * season.speed_excess))
    s = {"teams": len(season), "pairs": len(pairs), "events": int(pairs.event.nunique()),
         "SP1": {"rho": rho1, "p": p1, "held": rho1 > 0 and p1 < 0.05},
         "SP2": {"rho": rho2, "lo": lo2, "hi": hi2, "held": lo2 > 0},
         "slope_share_per_kmh": float(b),
         "ferrari_powered_remainder": float(season.loc[season.maker == HF_MAKER, "remainder"].mean())}
    return s, pairs, season


def rounded(x):
    """Six decimals, so the file is identical on every machine."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x), 6) if isinstance(x, (float, np.floating)) else bool(x) if isinstance(x, np.bool_) else x


def main():
    traps = pd.read_csv(OUT / "traps_2026.csv")
    teams = pd.read_csv(R / "pu_clipping" / "teams_2026.csv")
    clip = pd.read_csv(R / "pu_clipping" / "race_team_excess.csv")[["event", "team", "excess", "laps"]]
    left_out = sorted(set(traps.event) - set(centred_team_speed(traps, teams, "quali_trap_kmh").event))
    s, pairs, season = analyse(traps, teams, clip)
    check, _, _ = analyse(traps, teams, clip, "race_trap_kmh")
    OUT.mkdir(parents=True, exist_ok=True)
    pairs.round(6).to_csv(OUT / "pairs.csv", index=False)
    season.round(6).to_csv(OUT / "teams.csv")
    summary = {**s, "left_out_events": left_out, "race_trap_check": {k: check[k] for k in ("SP1", "SP2")}}
    (OUT / "summary.json").write_text(json.dumps(rounded(summary), indent=2) + "\n")
    print(season.sort_values("speed_excess").round(4).to_string())
    for m in ("SP1", "SP2"):
        print(f"{m}: {'held' if s[m]['held'] else 'not held'} {s[m]}")
    print(f"race speed-trap check (decides nothing): SP1 {check['SP1']}, SP2 {check['SP2']}")
    print(f"Ferrari-powered teams' remainder after speed: {s['ferrari_powered_remainder']:+.4f}; left out: {left_out}")


if __name__ == "__main__":
    main()
