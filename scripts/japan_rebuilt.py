"""Japan's model rows on the rebuilt track, beside the originals (research log, 2026-12-22).

    python scripts/japan_rebuilt.py               # after scripts/kaggle_japan_rebuilt.md: hindcast and forecast
    python scripts/japan_rebuilt.py --tree DIR    # after scripts/kaggle_japan_rest.md: a results folder with
                                                  # Japan replaced everywhere, for the verdict scripts to read
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forecast_2027 import forecast, remeasured  # noqa: E402
from hindcast_2026 import model_drop_kmh, table  # noqa: E402

NEW = Path("results/japan_rebuilt")
RACE = Path("results/fia_fix_calendar_c")
FORECAST = (Path("results/forecast_2027_a"), Path("results/forecast_2027_b"))
OBSERVED = Path("results/multi_rebased_mid/R/race_summary.csv")
CHECK, REDONE = "China", "Japan"
REST = {"lift_coast": "fia_fix_calendar_lc", "altitude": "fia_fix_calendar_alt", "car_low": "fia_fix_calendar_low",
        "car_high": "fia_fix_calendar_high", "push": "quali_push", "neutral": "quali_neutral",
        "price_85": "energy_price_85", "price_80": "energy_price_80",
        **{f"advisor/q_{q}": f"advisor/q_{q}" for q in range(50, 95, 5)}}
REST_CHECKED = ("lift_coast", "push")   # the two solver modes the first check did not cover
INPUTS = ("multi_rebased_mid/R/race_summary.csv", "quali_real/Q/race_summary.csv", "forecast_2027.csv")
MAX_LAP_S, MAX_DROP_KMH = 0.01, 0.5


def check(new: Path = NEW) -> dict:
    """The unchanged circuit must repeat its recorded laps and drops, or nothing below is read."""
    a, b = (pd.read_csv(d / "runs.csv").query("event == @CHECK").set_index("cap_kw") for d in (RACE, new / "race"))
    lap = [abs(a.lap_s[c] - b.lap_s[c]) for c in (250.0, 350.0)]
    drop = [abs(model_drop_kmh(RACE / "profiles", CHECK, c) - model_drop_kmh(new / "race/profiles", CHECK, c))
            for c in (250, 350)]
    keys = ["curve", "superclip_kw"]
    a, b = (remeasured(d).query("event == @CHECK").set_index(keys) for d in (FORECAST[0], new / "forecast"))
    if len(b) != 8:
        raise SystemExit(f"{len(b)} of 8 {CHECK} forecast solves found")
    lap += list((a.lap_s - b.lap_s).abs())
    drop += list((a.model_drop_kmh - b.model_drop_kmh).abs())
    return {"max_lap_difference_s": max(lap), "max_drop_difference_kmh": max(drop),
            "passed": bool(max(lap) <= MAX_LAP_S and max(drop) <= MAX_DROP_KMH)}


def swapped(olds: tuple, new: Path, to: Path) -> Path:
    """The recorded runs with only the redone circuit's rows and profiles replaced."""
    (to / "profiles").mkdir(parents=True)
    rows = []
    for old in olds:
        for p in (old / "profiles").glob("*.npz"):
            if not p.name.startswith(f"{REDONE}_"):
                shutil.copy(p, to / "profiles")
        rows.append(pd.read_csv(old / "runs.csv").query("event != @REDONE"))
    for p in (new / "profiles").glob(f"{REDONE}_*.npz"):
        shutil.copy(p, to / "profiles")
    rows.append(pd.read_csv(new / "runs.csv").query("event == @REDONE"))
    pd.concat(rows, ignore_index=True).to_csv(to / "runs.csv", index=False)
    return to


def hindcast(runs: Path) -> dict:
    t = table(runs, OBSERVED)
    j = t.set_index("event").loc[REDONE]
    agree = int(((t.model_drop_kmh >= 3) == (t.clip_share >= 0.5)).sum())
    rho = float(spearmanr(t.model_drop_kmh, t.observed_drop_kmh).statistic)
    return {"japan_model_drop_kmh": round(float(j.model_drop_kmh), 2),
            "japan_real_drop_kmh": round(float(j.observed_drop_kmh), 2),
            "Y1_spearman": round(rho, 3), "Y1_held": rho >= 0.6,
            "Y2_agree": agree, "races": len(t), "Y2_held": agree / len(t) >= 0.8}


def forecasts(outs: list, baseline: Path) -> dict:
    t = forecast(outs, baseline)
    j = t.loc[REDONE]
    return {"japan": {k: (round(float(j[k]), 2) if k.endswith("kmh") else str(j[k])) for k in t.columns},
            "less": sorted(t.index[t.direction == "less"]), "more": sorted(t.index[t.direction == "more"])}


def check_rest(new: Path) -> dict:
    lap, drop = [], []
    for name in REST_CHECKED:
        old = Path("results") / REST[name]
        a, b = (pd.read_csv(d / "runs.csv").query("event == @CHECK").set_index("cap_kw") for d in (old, new / name))
        for cap in (250.0, 350.0):
            lap.append(abs(a.lap_s[cap] - b.lap_s[cap]))
            drop.append(abs(model_drop_kmh(old / "profiles", CHECK, int(cap))
                            - model_drop_kmh(new / name / "profiles", CHECK, int(cap))))
    return {"max_lap_difference_s": max(lap), "max_drop_difference_kmh": max(drop),
            "passed": bool(max(lap) <= MAX_LAP_S and max(drop) <= MAX_DROP_KMH)}


def tree(to: Path, new: Path = NEW) -> Path:
    """The results folders the paper's numbers come from, with Japan's rows replaced in each."""
    swapped((RACE,), new / "race", to / RACE.name)
    for name, old in REST.items():
        swapped((Path("results") / old,), new / "rest" / name, to / old)
    swapped(tuple(Path(f"results/forecast_2027_lc_{x}") for x in "ab"), new / "rest/forecast_lc",
            to / "forecast_2027_lc")
    for name in INPUTS:
        (to / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path("results") / name, to / name)
    return to


def compare(new: Path = NEW) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        race = swapped((RACE,), new / "race", Path(tmp) / "race")
        fc = swapped(FORECAST, new / "forecast", Path(tmp) / "forecast")
        return {"hindcast": {"recorded": hindcast(RACE), "rebuilt": hindcast(race)},
                "forecast": {"recorded": forecasts(list(FORECAST), RACE), "rebuilt": forecasts([fc], race)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path)
    args = ap.parse_args()
    if args.tree:
        c = check_rest(NEW / "rest")
        print(json.dumps(c, indent=1))
        if not c["passed"]:
            return 1
        print(f"Japan replaced in every folder under {tree(args.tree)}")
        return 0
    out = {"check": check()}
    if out["check"]["passed"]:
        out.update(compare())
    (NEW / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["check"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
