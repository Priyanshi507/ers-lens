"""Do the model's optimal laps obey the FIA's limit on how fast electrical power may fall, and what changes when
they must? Rule and predictions PF1-PF5: research log, 2026-12-23.

    python scripts/power_fall.py audit                 # published laps against the rule -> results/power_fall/audit.csv
    python scripts/power_fall.py solve                 # 18 circuits, both caps, with and without the rule, on one grid
    python scripts/power_fall.py judge                 # PF1-PF5 -> results/power_fall/summary.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from erslens.params import load_car_params
from erslens.power_fall import illegal_falls
from erslens.track import Track
from fia_fix import BOTH_RULES_W, main as solve_circuits
from hindcast_2026 import table

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/power_fall"
PUBLISHED, OFF, ON = ROOT / "results/fia_fix_calendar_c", OUT / "off", OUT / "on"
GRID = ("0.25", "161")
OBSERVED = ROOT / "results/multi_rebased_mid/R/race_summary.csv"
REAL_CLIP = 0.5     # share of clean laps, as Y2
CLIP_KMH = 3.0


def rates() -> dict:
    return yaml.safe_load((ROOT / "configs/power_fall_2026.yaml").read_text())["kw_per_s"]


def circuits() -> list:
    """The 18 circuits of finding 9, which PF1-PF5 are about."""
    solved = set(pd.read_csv(PUBLISHED / "runs.csv").event)
    return [e for e in rates() if e in solved]


def audit(folder: Path) -> pd.DataFrame:
    car = load_car_params(ROOT / "configs/car_2026.yaml")
    rows = []
    for event, rate in ((e, rates()[e]) for e in circuits()):
        for cap in (int(c / 1e3) for c in BOTH_RULES_W):
            z = np.load(folder / "profiles" / f"{event}_original_{cap}.npz")
            track = Track(event, z["distance_m"], z["v_limit"], np.zeros(len(z["v"]), bool))
            rows.append({"event": event, "cap_kw": cap, "rate_kw_per_s": rate,
                         **illegal_falls(track, car, z, rate * 1e3, start_cut_w=150e3)})
    return pd.DataFrame(rows)


def solve(events: list):
    for folder, rule in ((OFF, "unlimited"), (ON, "fia")):
        sys.argv = ["fia_fix.py", "--cars", "original", "--caps", "250", "350", "--grid", *GRID, "--out", str(folder),
                    "--power-fall", rule, "--events", *events]
        solve_circuits()


def judge(old: Path, new: Path, observed: Path) -> dict:
    runs = pd.read_csv(new / "runs.csv")
    legal = audit(new)
    a, b = (table(d, observed).set_index("event") for d in (old, new))
    clips = b.clip_share >= REAL_CLIP
    ratio = lambda t: (t.model_drop_kmh / t.observed_drop_kmh)[clips]
    lap = runs.pivot_table(index="event", columns="cap_kw", values="lap_s")
    clip = runs.pivot_table(index="event", columns="cap_kw", values="superclip_mj")
    right = lambda t: int(((t.model_drop_kmh >= CLIP_KMH) == clips).sum())
    rank = lambda t: float(spearmanr(t.model_drop_kmh, t.observed_drop_kmh)[0])
    c1, c3 = int((clip[350] > clip[250]).sum()), int((lap[350] - lap[250] <= 0.02).sum())
    s = {"solves": len(runs), "converged": int(runs.converged.astype(bool).sum()),
         "illegal_runs": int(legal.illegal_runs.sum()), "races": len(b), "clipping_races": int(clips.sum()),
         "size_ratio_before": float(ratio(a).median()), "size_ratio_after": float(ratio(b).median()),
         "size_error_before_kmh": float((a.model_drop_kmh - a.observed_drop_kmh).abs().mean()),
         "size_error_after_kmh": float((b.model_drop_kmh - b.observed_drop_kmh).abs().mean()),
         "calls_right_before": right(a), "calls_right_after": right(b),
         "spearman_before": rank(a), "spearman_after": rank(b), "C1": c1, "C3": c3}
    s["PF1_held"] = s["illegal_runs"] == 0 and s["converged"] == s["solves"] == 36
    s["PF2_held"] = s["size_ratio_after"] < 1.5
    s["PF3_held"] = s["size_error_after_kmh"] <= 0.75 * s["size_error_before_kmh"]
    s["PF4_held"] = s["calls_right_after"] >= 14
    s["PF5_held"] = c1 >= 15 and c3 == 18
    b.assign(before_kmh=a.model_drop_kmh).round(3).to_csv(new.parent / "drops.csv")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["audit", "solve", "judge"])
    ap.add_argument("--events", nargs="+", default=circuits(), help="solve only these circuits")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "audit":
        t = audit(PUBLISHED)
        t.round(1).to_csv(OUT / "audit.csv", index=False)
        print(t.round(1).to_string(index=False))
        print(t.groupby("cap_kw")[["runs", "illegal_runs"]].sum())
        return
    if args.step == "solve":
        solve(args.events)
        return
    s = judge(OFF, ON, OBSERVED)
    (OUT / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
