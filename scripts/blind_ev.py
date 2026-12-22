"""The blind battery test on a real electric car: seal an estimate from speed, then score it (research log, 2026-12-23).

    python scripts/blind_ev.py seal LAPS.csv --mass-kg 1200 --cda-m2 1.0 --drive-max-kw 500 --regen-max-kw 200 --out sealed.json
    python scripts/blind_ev.py score sealed.json MEASURED.csv

LAPS.csv: lap, time_s, speed_kmh, and elevation_m, x_m, y_m if known. MEASURED.csv: lap, net_kwh (battery terminals).
Seal prints a SHA-256 to publish or send before the measurement is seen. Neither data file goes in the repository.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from erslens.evblind import Car, estimate, public_quality

MAX_ERROR, MIN_RHO, RANK_LAPS, COVER_LAPS, MIN_COVER = 0.10, 0.7, 8, 5, 0.6


def seal(laps: pd.DataFrame, car: Car) -> dict:
    out = {"car": vars(car), "laps": {}}
    for lap, d in laps.groupby("lap"):
        d = d.sort_values("time_s")
        t, v = d.time_s.to_numpy(float), d.speed_kmh.to_numpy(float)
        extra = {k: d[c].to_numpy(float) for k, c in (("elevation_m", "elevation_m"), ("x", "x_m"), ("y", "y_m")) if c in d}
        full = estimate(car, t, v, **extra)
        tp, vp = public_quality(t, v)
        public = estimate(car, tp, vp, **{k: np.interp(tp, t, x) for k, x in extra.items()})
        out["laps"][str(lap)] = {"net_kwh": full["net_kwh"].round(4).tolist(), "public_net_kwh": public["net_kwh"].round(4).tolist()}
    return out


def score(sealed: dict, measured: pd.DataFrame) -> dict:
    m = measured.assign(lap=measured.lap.astype(str)).set_index("lap").net_kwh
    e = pd.DataFrame({k: v["net_kwh"] for k, v in sealed["laps"].items()}, index=["lo", "mid", "hi"]).T
    p = pd.DataFrame({k: v["public_net_kwh"] for k, v in sealed["laps"].items()}, index=["lo", "mid", "hi"]).T
    if set(m.index) != set(e.index):
        raise SystemExit("the measured laps are not the sealed laps")
    m = m.reindex(e.index)
    inside = (m >= e.lo) & (m <= e.hi)
    out = {"laps": len(m), "EV1_median_error": round(float((e.mid / m - 1).abs().median()), 4),
           "EV2_inside_80": round(float(inside.mean()), 3), "EV3_median_error_public": round(float((p.mid / m - 1).abs().median()), 4)}
    out["EV1"] = out["EV1_median_error"] <= MAX_ERROR
    out["EV2"] = bool(inside.mean() >= (MIN_COVER if len(m) >= COVER_LAPS else 1.0))
    out["EV3"] = out["EV3_median_error_public"] <= MAX_ERROR
    if len(m) >= RANK_LAPS:
        out["EV4_spearman"] = round(float(spearmanr(e.mid, m).statistic), 3)
        out["EV4"] = out["EV4_spearman"] >= MIN_RHO
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal")
    s.add_argument("laps", type=Path)
    for name in ("mass-kg", "cda-m2", "drive-max-kw", "regen-max-kw"):
        s.add_argument(f"--{name}", type=float, required=True)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("score")
    c.add_argument("sealed", type=Path)
    c.add_argument("measured", type=Path)
    a = ap.parse_args()
    if a.cmd == "seal":
        if a.out.exists():
            raise SystemExit(f"{a.out} exists; a sealed estimate is never overwritten")
        car = Car(a.mass_kg, a.cda_m2, a.drive_max_kw * 1e3, a.regen_max_kw * 1e3)
        a.out.write_text(json.dumps(seal(pd.read_csv(a.laps), car), indent=1) + "\n")
        print(f"sealed {a.out}  SHA-256 {hashlib.sha256(a.out.read_bytes()).hexdigest()}")
    else:
        print(json.dumps(score(json.loads(a.sealed.read_text()), pd.read_csv(a.measured)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
