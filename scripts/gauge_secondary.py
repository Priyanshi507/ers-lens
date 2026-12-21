"""Secondary tests of the Gauge pilot, S1 and S2 (research log 2026-12-22), registered before any broadcast
reading was transcribed. They read only what `gauge.py score` writes, so they run after it and cannot change G1.

S1, the bands mean something: over the clear readings, the width of the Gauge's 10-90% band predicts its error.
S2, the Gauge is right where physics says it can be: a charge-neutral lap's speeds depend on charge only where
the battery reaches empty or full, so readings the broadcast shows near either end are read better than
readings in the middle.

Error is rank-based, because the broadcast shows percent and the Gauge megajoules: the absolute difference
between a reading's percentile rank among the Gauge's medians and among the displayed values.

    python scripts/gauge_secondary.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gauge"
LOW, HIGH = 25.0, 75.0       # displayed percent: at or below LOW, or at or above HIGH, counts as near an end
N_PERM, SEED, ALPHA = 10000, 0, 0.05


def rank_error(gauge: np.ndarray, shown: np.ndarray) -> np.ndarray:
    n = len(gauge)
    return np.abs(rankdata(gauge) / n - rankdata(shown) / n)


def s1(width: np.ndarray, err: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Spearman between band width and error, with a one-sided permutation p (width shuffled)."""
    def rho(w):
        r = spearmanr(w, err).statistic
        return 0.0 if not np.isfinite(r) else float(r)

    observed = rho(width)
    rng = np.random.default_rng(seed)
    perm = np.array([rho(rng.permutation(width)) for _ in range(n_perm)])
    p = float((1 + np.sum(perm >= observed)) / (1 + n_perm))
    return {"spearman": observed, "p": p, "held": bool(observed > 0 and p < ALPHA)}


def s2(shown: np.ndarray, err: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Mean error in the middle minus mean error near the ends, with a one-sided permutation p."""
    end = (shown <= LOW) | (shown >= HIGH)
    if end.all() or not end.any():
        return {"n_end": int(end.sum()), "n_middle": int((~end).sum()), "difference": None, "p": None, "held": False}

    def diff(mask):
        return float(err[~mask].mean() - err[mask].mean())

    observed = diff(end)
    rng = np.random.default_rng(seed)
    perm = np.array([diff(rng.permutation(end)) for _ in range(n_perm)])
    p = float((1 + np.sum(perm >= observed)) / (1 + n_perm))
    return {"n_end": int(end.sum()), "n_middle": int((~end).sum()), "difference": observed, "p": p,
            "held": bool(observed > 0 and p < ALPHA)}


def main() -> int:
    scored, g1 = OUT / "readings_scored.csv", OUT / "g1.json"
    if not scored.exists() or not g1.exists():
        print("refused: run `gauge.py score` first; S1 and S2 read its output")
        return 3
    df = pd.read_csv(scored)
    err = rank_error(df["gauge_mj"].to_numpy(float), df["displayed"].to_numpy(float))
    width = (df["gauge_q90_mj"] - df["gauge_q10_mj"]).to_numpy(float)
    result = {"n_clear": len(df), "g1_commit": json.loads(g1.read_text()).get("commit"),
              "s1_band_predicts_error": s1(width, err),
              "s2_ends_read_better": s2(df["displayed"].to_numpy(float), err)}
    (OUT / "secondary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
