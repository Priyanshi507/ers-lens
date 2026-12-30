"""Real twins in the Vehicle Energy Dataset: does speed give away the battery of a real hybrid?

    python scripts/twins_ved.py prepare <folder with VED_*_week.csv> <VED_Static_Data_PHEV&EV.xlsx>
    python scripts/twins_ved.py seal              # pairs of the 22 test cars, chosen without any battery column
    python scripts/twins_ved.py score             # once, after the pairs are public
    python scripts/twins_ved.py score --cars development
    python scripts/twins_ved.py plot

Data: Oh, LeBlanc and Peng, github.com/gsoh/VED, Apache 2.0. Predictions RT1-RT5: research log, 2026-12-30.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from erslens.twins import car_tables, explained, find_twins, groups, read_battery

ROOT = Path(__file__).parents[1]
CACHE = ROOT / "data" / "cache" / "ved"
OUT = ROOT / "results" / "twins_ved"
DEVELOPMENT = [10, 11, 398, 457, 537]
LENGTH_M = 500
MIN_PAIRS, MIN_PAIRS_SHARE, MIN_CARS = 20, 10, 5
COLUMNS = ["DayNum", "VehId", "Trip", "Timestamp(ms)", "Latitude[deg]", "Longitude[deg]", "Vehicle Speed[km/h]",
           "Engine RPM[RPM]", "OAT[DegC]", "HV Battery Current[A]", "HV Battery Voltage[V]"]
MARKS = {"RT1": ("battery only: speed explains at least 0.85", 0.85), "RT2": ("engine used: speed explains at most 0.30", 0.30),
         "RT3": ("cars whose twins differ more once the engine is used: at least 90%", 0.90),
         "RT4": ("how many times more they differ: at least 3", 3.0),
         "RT5": ("engine used for the same share of the stretch: speed explains at least 0.70", 0.70)}


def prepare(folder: Path, static: Path):
    ids = set(pd.read_excel(static).iloc[:, 0])
    d = pd.concat([x[x.VehId.isin(ids)] for x in (pd.read_csv(f, usecols=COLUMNS) for f in sorted(folder.rglob("VED_*_week.csv")))])
    CACHE.mkdir(parents=True, exist_ok=True)
    dev = d.VehId.isin(DEVELOPMENT)
    d[dev].to_parquet(CACHE / "development.parquet")
    d[~dev].to_parquet(CACHE / "test_with_battery.parquet")
    d[~dev].drop(columns=[c for c in d if "Battery" in c]).to_parquet(CACHE / "test.parquet")
    print(f"{d.VehId.nunique()} cars, {len(d):,} rows")


def pairs(d: pd.DataFrame) -> pd.DataFrame:
    found = [find_twins(car_tables(g), LENGTH_M).assign(car=car) for car, g in d.groupby("VehId")]
    return pd.concat([p for p in found if len(p)], ignore_index=True).round({"speed_rms_kmh": 3, "mean_kmh": 2})


def summary(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for car, q in p.groupby("car"):
        row = {"car": car}
        for name, m in groups(q).items():
            x = q[m]
            row |= {f"{name}_pairs": len(x), f"{name}_explained": explained(x) if len(x) > 2 else np.nan,
                    f"{name}_diff": (x.wh_km_a - x.wh_km_b).abs().median()}
        rows.append(row)
    return pd.DataFrame(rows)


def judge(s: pd.DataFrame) -> dict:
    batt, used = s[s.battery_only_pairs >= MIN_PAIRS], s[s.engine_used_pairs >= MIN_PAIRS]
    share = s[s.same_engine_share_pairs >= MIN_PAIRS_SHARE]
    both = s[(s.battery_only_pairs >= MIN_PAIRS) & (s.engine_used_pairs >= MIN_PAIRS)]
    ratio = both.engine_used_diff / both.battery_only_diff
    value = {"RT1": (batt.battery_only_explained.median(), len(batt)), "RT2": (used.engine_used_explained.median(), len(used)),
             "RT3": ((ratio > 1).mean(), len(both)), "RT4": (ratio.median(), len(both)),
             "RT5": (share.same_engine_share_explained.median(), len(share))}
    out = {}
    for k, (v, n) in value.items():
        ok = v <= MARKS[k][1] if k == "RT2" else v >= MARKS[k][1]
        out[k] = {"mark": MARKS[k][0], "value": round(float(v), 4), "cars": int(n),
                  "verdict": ("held" if ok else "not held") if n >= MIN_CARS else "not judged, too few cars"}
    return out


def informative(p: pd.DataFrame, s: pd.DataFrame, d: pd.DataFrame) -> dict:
    """Not registered: cars redrawn at random, the engine running all the way, all pairs of a hybrid, closer matches, 1 km stretches."""
    rng = np.random.default_rng(0)
    draws = [[v["value"] for v in judge(s.iloc[rng.integers(0, len(s), len(s))]).values()] for _ in range(2000)]
    lo, hi = np.nanpercentile(np.array(draws, float), [2.5, 97.5], axis=0).round(2)
    on = s[s.engine_throughout_pairs >= MIN_PAIRS_SHARE]
    hybrids = p[p.car.isin(s.car[s.engine_used_pairs > 0])]
    every = [explained(q) for _, q in hybrids.groupby("car") if len(q) >= MIN_PAIRS]
    longer = []
    for car, g in d.groupby("VehId"):
        tables = car_tables(g)
        q = find_twins(tables, 2 * LENGTH_M)
        if len(q):
            longer.append(read_battery(q, tables, 2 * LENGTH_M).assign(car=car).dropna(subset=["wh_km_a", "wh_km_b"]))
    longer = judge(summary(pd.concat(longer)))
    close = judge(summary(p[p.speed_rms_kmh <= 3]))
    return {"interval_95": {k: [a, b] for k, a, b in zip(MARKS, lo.tolist(), hi.tolist())},
            "engine_throughout": {"cars": len(on), "median_explained": round(float(on.engine_throughout_explained.median()), 3)},
            "every_pair_of_a_hybrid": {"cars": len(every), "median_explained": round(float(np.median(every)), 3)},
            "speed_within_3_kmh": {k: close[k]["value"] for k in MARKS},
            "stretches_of_1_km": {k: [longer[k]["value"], longer[k]["cars"]] for k in MARKS}}


def score(cars: str):
    if cars == "test":
        p = pd.read_csv(OUT / "pairs.csv")
        d = pd.read_parquet(CACHE / "test_with_battery.parquet")
    else:
        d = pd.read_parquet(CACHE / "development.parquet")
        p = pairs(d)
    p = pd.concat([read_battery(q.reset_index(drop=True), car_tables(d[d.VehId == car]), LENGTH_M) for car, q in p.groupby("car")])
    missing = int(p[["wh_km_a", "wh_km_b"]].isna().any(axis=1).sum())
    p = p.dropna(subset=["wh_km_a", "wh_km_b"])
    s = summary(p)
    verdicts = judge(s)
    rng = np.random.default_rng(0)
    mixed = p[groups(p)["battery_only"]].copy()
    mixed["wh_km_b"] = mixed.groupby("car").wh_km_b.transform(lambda x: rng.permutation(x.to_numpy()))
    pooled = {k: {"pairs": int(m.sum()), "explained": round(explained(p[m]), 3), "median_diff_wh_km":
                  round(float((p[m].wh_km_a - p[m].wh_km_b).abs().median()), 1)} for k, m in groups(p).items()}
    pooled["check_shuffled_battery_only"] = round(explained(mixed), 3)
    p.round({c: 3 for c in p if c.startswith(("wh_", "engine_"))}).to_csv(OUT / f"{cars}_twins.csv", index=False)
    s.round(4).to_csv(OUT / f"{cars}_cars.csv", index=False)
    (OUT / f"{cars}.json").write_text(json.dumps({"verdicts": verdicts, "pooled": pooled, "pairs": len(p), "pairs_without_battery_reading": missing,
                                                    "for_information": informative(p, s, d)}, indent=2) + "\n")
    print(s.round(2).to_string(index=False), json.dumps({"verdicts": verdicts, "pooled": pooled}, indent=1), sep="\n")


def plot(length_m: int = 2000):
    """The closest 2 km pair of any test hybrid whose engine ran in just one of the two trips, and every car's score."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pd.read_parquet(CACHE / "test_with_battery.parquet")
    best = None
    for car, g in d.groupby("VehId"):
        tables = car_tables(g)
        q = find_twins(tables, length_m)
        if len(q):
            q = read_battery(q, tables, length_m).dropna()
            q = q[(np.minimum(q.engine_a, q.engine_b) == 0) & (np.maximum(q.engine_a, q.engine_b) > 0.5)]
            if len(q) and (best is None or q.speed_rms_kmh.min() < best[0]):
                best = (q.speed_rms_kmh.min(), car, tables, q.loc[q.speed_rms_kmh.idxmin()])
    rms, car, tables, r = best
    n = int(length_m / 10)
    s = pd.read_csv(OUT / "test_cars.csv")
    blue, red, ink = "#1f6fb4", "#d1495b", "#333333"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), width_ratios=[1, 1, 1.25], layout="constrained")
    for side in "ab":
        x = tables[int(r[f"rec_{side}"])].iloc[int(r[f"i_{side}"]):int(r[f"i_{side}"]) + n + 1]
        on = r[f"engine_{side}"] > 0
        color, label = (red, "engine helped") if on else (blue, "battery only")
        km = np.arange(n + 1) / 100
        ax[0].plot(km, x.v * 3.6, color=color, lw=1.6, label=label)
        ax[1].plot(km, (x.kwh - x.kwh.iloc[0]) * 1e3, color=color, lw=1.8, label=label)
    ax[0].set(title="Same car, same road,\nalmost the same speed", xlabel="Distance (km)", ylabel="Speed (km/h)", ylim=(0, None))
    ax[1].set(title="Not the same battery", xlabel="Distance (km)", ylabel="Energy taken from the battery (Wh)")
    ax[1].axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
    ax[0].legend(frameon=False, loc="lower right")
    rng = np.random.default_rng(1)
    for x, (k, need, color) in enumerate([("battery_only", MIN_PAIRS, blue), ("engine_used", MIN_PAIRS, red),
                                          ("engine_throughout", MIN_PAIRS_SHARE, red)]):
        y = s.loc[s[f"{k}_pairs"] >= need, f"{k}_explained"]
        ax[2].scatter(x + rng.uniform(-0.12, 0.12, len(y)), y, s=26, color=color, alpha=0.65, lw=0)
        ax[2].hlines(y.median(), x - 0.27, x + 0.27, color=ink, lw=2)
        ax[2].text(x + 0.3, y.median(), f"{y.median():.2f}", va="center", color=ink)
    ax[2].axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
    ax[2].set(title="How much of the battery speed explains\n(each dot one car, line the median)", xlim=(-0.5, 2.7), ylim=(-0.5, 1.05),
              xticks=[0, 1, 2], xticklabels=["battery\nonly", "engine\nused", "engine on\nall the way"], ylabel="Share explained (1 = all)")
    fig.savefig(ROOT / "docs" / "real_twins.png", dpi=200)
    e = {k: round(float(r[k]), 2) for k in ("speed_rms_kmh", "wh_km_a", "wh_km_b", "engine_a", "engine_b")}
    (OUT / "figure_pair.json").write_text(json.dumps({"car": int(car), "length_m": length_m, **e}, indent=2) + "\n")
    print(car, e)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("folder", type=Path)
    a.add_argument("static", type=Path)
    sub.add_parser("seal")
    sub.add_parser("plot")
    b = sub.add_parser("score")
    b.add_argument("--cars", choices=["test", "development"], default="test")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "prepare":
        prepare(args.folder, args.static)
    elif args.step == "seal":
        p = pairs(pd.read_parquet(CACHE / "test.parquet"))
        p.to_csv(OUT / "pairs.csv", index=False)
        print(f"{len(p):,} pairs, {p.car.nunique()} cars, sha256 {hashlib.sha256((OUT / 'pairs.csv').read_bytes()).hexdigest()}")
    elif args.step == "plot":
        plot()
    else:
        score(args.cars)


if __name__ == "__main__":
    main()
