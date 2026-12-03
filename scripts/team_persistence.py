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


def rank_interval(per_race: np.ndarray, draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    boots = [per_race[rng.integers(0, len(per_race), len(per_race))].mean() for _ in range(draws)]
    return float(per_race.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def scores(f: pd.DataFrame) -> dict:
    """TP2 as registered gives no interval when a race's correlation is undefined (every team's
    excess equal, as at Singapore); the variant leaving such races out was added after the run
    and is reported beside it, labelled as such (research log 2026-12-03)."""
    actual_varies = f.groupby("event").actual.transform("nunique") > 1
    per_race = f.groupby("event").apply(
        lambda g: spearmanr(g.forecast, g.actual).statistic if g.actual.nunique() > 1 else np.nan, include_groups=False)
    mse, base = float(((f.forecast - f.actual) ** 2).mean()), float((f.actual ** 2).mean())
    _, lo, hi = rank_interval(per_race.to_numpy())
    rho_d, lo_d, hi_d = rank_interval(per_race.dropna().to_numpy())
    return {"pairs": len(f), "races": int(f.event.nunique()), "mse": mse, "mse_baseline": base,
            "TP1": {"held": mse < base},
            "TP2": {"mean_rho": rho_d, "lo": lo, "hi": hi, "held": bool(rho_d > 0 and lo > 0)},
            "TP2_undefined_races_left_out_after_the_run": {
                "races": int(per_race.notna().sum()), "left_out": sorted(per_race[per_race.isna()].index),
                "mean_rho": rho_d, "lo": lo_d, "hi": hi_d, "positive": int((per_race.dropna() > 0).sum()),
                "would_hold": bool(rho_d > 0 and lo_d > 0)},
            "pairs_where_actual_varies": int(actual_varies.sum())}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, float) and np.isnan(x):
        return None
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
    t2, d = s["TP2"], s["TP2_undefined_races_left_out_after_the_run"]
    print(f"TP2 as registered: mean Spearman {t2['mean_rho']:.3f} (95% {t2['lo']:.3f} to {t2['hi']:.3f}): "
          f"{'held' if t2['held'] else 'not held'}")
    print(f"  leaving out races with no variation, added after the run: {d['mean_rho']:.3f} "
          f"(95% {d['lo']:.3f} to {d['hi']:.3f}) over {d['races']} races, positive at {d['positive']}; left out {d['left_out']}")
    print(f"unshrunk check (decides nothing): MSE {plain['mse']:.5f}, "
          f"mean Spearman {plain['TP2_undefined_races_left_out_after_the_run']['mean_rho']:.3f}")


if __name__ == "__main__":
    main()
