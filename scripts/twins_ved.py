"""Real twins in the Vehicle Energy Dataset: does speed give away the battery of a real hybrid?

    python scripts/twins_ved.py prepare <folder with VED_*_week.csv> <VED_Static_Data_PHEV&EV.xlsx>
    python scripts/twins_ved.py seal              # pairs of the 22 test cars, chosen without any battery column
    python scripts/twins_ved.py score             # once, after the pairs are public
    python scripts/twins_ved.py score --cars development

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
        out[k] = {"mark": MARKS[k][0], "value": round(float(v), 3), "cars": int(n),
                  "verdict": ("held" if ok else "not held") if n >= MIN_CARS else "not judged, too few cars"}
    return out


def score(cars: str):
    if cars == "test":
        p = pd.read_csv(OUT / "pairs.csv")
        d = pd.read_parquet(CACHE / "test_with_battery.parquet")
    else:
        d = pd.read_parquet(CACHE / "development.parquet")
        p = pairs(d)
    p = pd.concat([read_battery(q.reset_index(drop=True), car_tables(d[d.VehId == car]), LENGTH_M) for car, q in p.groupby("car")])
    s = summary(p)
    verdicts = judge(s)
    rng = np.random.default_rng(0)
    mixed = p[groups(p)["battery_only"]].copy()
    mixed["wh_km_b"] = mixed.groupby("car").wh_km_b.transform(lambda x: rng.permutation(x.to_numpy()))
    pooled = {k: {"pairs": int(m.sum()), "explained": round(explained(p[m]), 3), "median_diff_wh_km":
                  round(float((p[m].wh_km_a - p[m].wh_km_b).abs().median()), 1)} for k, m in groups(p).items()}
    pooled["check_shuffled_battery_only"] = round(explained(mixed), 3)
    p.round({c: 3 for c in p if c.startswith(("wh_", "engine_"))}).to_csv(OUT / f"{cars}_twins.csv", index=False)
    s.round(3).to_csv(OUT / f"{cars}_cars.csv", index=False)
    (OUT / f"{cars}.json").write_text(json.dumps({"verdicts": verdicts, "pooled": pooled, "pairs": len(p)}, indent=2) + "\n")
    print(s.round(2).to_string(index=False), json.dumps({"verdicts": verdicts, "pooled": pooled}, indent=1), sep="\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("folder", type=Path)
    a.add_argument("static", type=Path)
    sub.add_parser("seal")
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
    else:
        score(args.cars)


if __name__ == "__main__":
    main()
