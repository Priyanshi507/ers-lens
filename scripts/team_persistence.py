"""Does a team's clipping excess carry over from race to race? TP1, TP2 (research log 2026-12-03).

    python scripts/team_persistence.py

Writes results/team_persistence: forecasts.csv, summary.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).parents[1]
R = ROOT / "results"
OUT = R / "team_persistence"
SHRINK_RACES = 3
FIRST = 4


def forecasts(ex: pd.DataFrame, order: list, shrink: float = SHRINK_RACES) -> pd.DataFrame:
    """One row per team at each race from the FIRST on: forecast from that team's earlier races only."""
    rows = []
    for k, event in enumerate(order, start=1):
        if k < FIRST:
            continue
        past = ex[ex.event.isin(order[:k - 1])].groupby("team").excess.agg(["sum", "size"])
        for r in ex[ex.event == event].itertuples():
            s, n = (past.loc[r.team, "sum"], past.loc[r.team, "size"]) if r.team in past.index else (0.0, 0)
            rows.append({"race_no": k, "event": event, "team": r.team, "actual": r.excess,
                         "forecast": s / (n + shrink), "past_races": int(n)})
    return pd.DataFrame(rows)


def scores(f: pd.DataFrame, draws: int = 2000, seed: int = 0) -> dict:
    per_race = f.groupby("event").apply(lambda g: spearmanr(g.forecast, g.actual).statistic, include_groups=False)
    rng = np.random.default_rng(seed)
    boots = [per_race.to_numpy()[rng.integers(0, len(per_race), len(per_race))].mean() for _ in range(draws)]
    mse, base = float(((f.forecast - f.actual) ** 2).mean()), float((f.actual ** 2).mean())
    rho, lo, hi = float(per_race.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {"pairs": len(f), "races": int(f.event.nunique()), "mse": mse, "mse_baseline": base,
            "TP1": {"held": mse < base}, "mean_rho": rho, "lo": lo, "hi": hi, "TP2": {"held": rho > 0 and lo > 0}}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return round(float(x), 6) if isinstance(x, (float, np.floating)) else x


def main():
    ex = pd.read_csv(R / "pu_clipping" / "race_team_excess.csv")
    dates = pd.read_csv(R / "multi_rebased_mid" / "R" / "race_summary.csv").set_index("event").date
    order = sorted(ex.event.unique(), key=lambda e: dates[e])
    f = forecasts(ex, order)
    s = scores(f)
    plain = scores(forecasts(ex, order, shrink=0))
    by_race = f.assign(err=(f.forecast - f.actual) ** 2, base=f.actual ** 2).groupby(["race_no", "event"])[["err", "base"]].mean()
    OUT.mkdir(parents=True, exist_ok=True)
    f.round(6).to_csv(OUT / "forecasts.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(rounded({**s, "unshrunk_check": plain}), indent=2) + "\n")
    print(by_race.round(5).to_string())
    print(f"TP1: MSE {s['mse']:.5f} vs field {s['mse_baseline']:.5f}: {'held' if s['TP1']['held'] else 'not held'}")
    print(f"TP2: mean Spearman {s['mean_rho']:.3f} (95% {s['lo']:.3f} to {s['hi']:.3f}) over {s['races']} races: "
          f"{'held' if s['TP2']['held'] else 'not held'}")
    print(f"unshrunk check (decides nothing): MSE {plain['mse']:.5f}, mean Spearman {plain['mean_rho']:.3f}")


if __name__ == "__main__":
    main()
