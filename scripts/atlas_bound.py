"""How well could a car's battery charge be read from one lap's speed? Two answers per circuit.

floor: the smallest root-mean-square error of any method, with the car known perfectly and no noise. It is
above zero only where different charges give the same optimal lap (results/atlas).
field: the error of one good method, the posterior mean under a Gaussian model of real lap-to-lap scatter,
when that scatter is added to the optimal laps. The scatter is measured on real 2026 race laps.

Descriptive, no prediction judged; design fixed in the research log (2026-12-22) before the numbers.

    python scripts/atlas_bound.py --laps <clone of github.com/TracingInsights/2026>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import atlas  # noqa: E402

LEVELS_MJ = atlas.g.LEVELS_J / 1e6
GUESS_MJ = float(np.std(LEVELS_MJ))   # always answering 2 MJ
SAME_KMH = 0.01
ROUNDING_KMH = 1.0
STEP_M = 50.0
NEAR_MEDIAN = 0.02
MIN_PAIRS = 200
BROKEN_KMH = 15.0   # added after the first run: a lap pair this far apart on average is broken speed data
TEMPERATURES = (1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0)
FOLDER = {"Australia": "Australian", "Austria": "Austrian", "Belgium": "Belgian", "Canada": "Canadian",
          "China": "Chinese", "Japan": "Japanese", "Miami": "Miami"}


def floor_mj(speed_kmh: np.ndarray, same_kmh: float) -> float:
    """RMSE of the best answer when laps within same_kmh everywhere cannot be told apart, levels equally likely."""
    n = len(speed_kmh)
    group = np.arange(n)
    for i in range(n):
        for j in range(i + 1, n):
            if np.abs(speed_kmh[i] - speed_kmh[j]).max() < same_kmh:
                group[group == group[j]] = group[i]
    best = np.array([LEVELS_MJ[group == g].mean() for g in group])
    return float(np.sqrt(np.mean((LEVELS_MJ - best) ** 2)))


def clean_pairs(laps: dict) -> list[tuple[int, int]]:
    """Consecutive green-flag laps of one stint on slick tyres, no pit stop, each within 2% of its stint's median."""
    df = pd.DataFrame({k: laps[k] for k in ("lap", "time", "stint", "status", "pin", "pout", "compound", "iacc")})
    df["time"] = pd.to_numeric(df.time, errors="coerce")
    ok = (df.time.notna() & (df.status.astype(str) == "1") & (df.pin.astype(str) == "None") & (df.lap > 1)
          & (df.pout.astype(str) == "None") & df.compound.isin(["SOFT", "MEDIUM", "HARD"])
          & (df.iacc.astype(str) == "True"))
    df = df[ok]
    df = df[(df.time / df.groupby("stint").time.transform("median") - 1).abs() <= NEAR_MEDIAN]
    stint = dict(zip(df.lap.astype(int), df.stint))
    return [(a, a + 1) for a in sorted(stint) if stint.get(a + 1) == stint[a]]


def lap_speed(path: Path, x: np.ndarray) -> np.ndarray | None:
    tel = json.loads(path.read_text())["tel"]
    r, v = np.array(tel["rel_distance"], float), np.array(tel["speed"], float)
    good = np.isfinite(r) & np.isfinite(v)
    r, v = r[good], v[good]
    if len(r) < 100 or np.any(np.diff(r) < 0):
        return None
    return np.interp(x, r, v)


def scatter(race: Path, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One lap's scatter: the difference of two consecutive laps over sqrt(2), and the driver of each row."""
    rows, who = [], []
    for table in sorted(race.glob("*/laptimes.json")):
        cache: dict[int, np.ndarray | None] = {}
        for a, b in clean_pairs(json.loads(table.read_text())):
            for lap in (a, b):
                f = table.parent / f"{lap}_tel.json"
                if lap not in cache:
                    cache[lap] = lap_speed(f, x) if f.exists() else None
            if cache[a] is not None and cache[b] is not None:
                rows.append((cache[b] - cache[a]) / np.sqrt(2))
                who.append(table.parent.name)
    return np.array(rows), np.array(who)


def shrunk_cov(e: np.ndarray) -> np.ndarray:
    """Ledoit and Wolf (2004): the zero-mean sample covariance pulled towards a multiple of the identity."""
    n, p = e.shape
    s = e.T @ e / n
    mu = np.trace(s) / p
    d2 = np.sum((s - mu * np.eye(p)) ** 2) / p
    b2 = (np.sum(np.sum(e ** 2, axis=1) ** 2) / n - np.sum(s ** 2)) / (n * p)
    w = min(max(b2 / d2, 0.0), 1.0)
    return w * mu * np.eye(p) + (1 - w) * s


def answers(noise: np.ndarray, laps: np.ndarray, precision: np.ndarray, temperature: float) -> np.ndarray:
    """Posterior-mean charge for every noise row added to every level's lap: (rows, true level)."""
    d = laps[:, None] - laps[None]                        # true level minus candidate
    quad = np.einsum("tcx,xy,tcy->tc", d, precision, d)
    cross = np.einsum("rx,xy,tcy->rtc", noise, precision, d)
    ll = -0.5 * (quad[None] + 2 * cross) / temperature
    w = np.exp(ll - ll.max(axis=2, keepdims=True))
    return (w @ LEVELS_MJ) / w.sum(axis=2)


def field_errors(noise: np.ndarray, who: np.ndarray, laps: np.ndarray) -> np.ndarray:
    """Squared errors (rows, true level); each half of the drivers is read with the other half's scatter."""
    names = np.unique(who)
    first = np.isin(who, names[::2])
    out = np.empty((len(noise), len(laps)))
    for test in (first, ~first):
        train = noise[~test]
        precision = np.linalg.inv(shrunk_cov(train))
        errs = [np.mean((answers(train, laps, precision, t) - LEVELS_MJ) ** 2) for t in TEMPERATURES]
        t = TEMPERATURES[int(np.argmin(errs))]
        out[test] = (answers(noise[test], laps, precision, t) - LEVELS_MJ) ** 2
    return out


def circuit(event: str, laps_dir: Path) -> dict:
    lv = atlas.load_levels(event)
    row = {"circuit": event, "floor_mj": round(floor_mj(lv["speed_kmh"], SAME_KMH), 3),
           "floor_whole_kmh_mj": round(floor_mj(lv["speed_kmh"], ROUNDING_KMH), 3)}
    length = float(np.load(atlas.ROOT / lv["source"])["length_m"])
    x = np.arange(STEP_M / 2, length, STEP_M)
    laps = np.array([np.interp(x, lv["distance_m"], v) for v in lv["speed_kmh"]])
    race = laps_dir / f"{FOLDER.get(event, event.replace(' Grand Prix', ''))} Grand Prix" / "Race"
    noise, who = scatter(race, x / length)
    row.update(lap_pairs=len(noise), drivers=len(np.unique(who)))
    if len(noise) < MIN_PAIRS:
        return row
    err = field_errors(noise, who, laps)
    by_level = np.sqrt(err.mean(axis=0))
    row.update(scatter_kmh=round(float(np.sqrt(np.mean(noise ** 2))), 2),
               field_mj=round(float(np.sqrt(err.mean())), 3),
               field_low_mj=round(float(np.sqrt(err[:, LEVELS_MJ <= 1.5].mean())), 3),
               field_high_mj=round(float(np.sqrt(err[:, LEVELS_MJ >= 2.0].mean())), 3))
    rms = np.sqrt(np.mean(noise ** 2, axis=1))
    kept = rms <= BROKEN_KMH
    row.update(median_pair_kmh=round(float(np.median(rms)), 2), broken_share=round(float(1 - kept.mean()), 3))
    if kept.sum() >= MIN_PAIRS:
        row["field_screened_mj"] = round(float(np.sqrt(field_errors(noise[kept], who[kept], laps).mean())), 3)
    row.update({f"field_{m:g}": round(float(e), 3) for m, e in zip(LEVELS_MJ, by_level)})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=Path, required=True)
    args = ap.parse_args()
    table = pd.DataFrame([circuit(e, args.laps) for e in atlas.CIRCUITS])
    table.to_csv(atlas.OUT / "bound.csv", index=False)
    print(f"guess: {GUESS_MJ:.3f} MJ")
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
