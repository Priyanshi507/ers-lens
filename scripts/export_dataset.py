"""The 2026 measurements as one documented open dataset (results/dataset), for Kaggle and Zenodo.

    python scripts/export_dataset.py

Every value comes from a file already in this repository; nothing is recomputed.
"""
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

import hindcast_2026

ROOT = Path(__file__).parents[1]
R = ROOT / "results"
OUT = R / "dataset"
CLIP_KMH = 3.0
# Races run partly wet are judged as registered and flagged (research log 2026-12-02).
WET_RACES = {"Bahrain Grand Prix"}
LAP_COLUMNS = ["event", "date", "driver", "team", "team_name", "maker", "lap", "lap_time_s", "top_speed_kmh",
               "end_speed_kmh", "flat_out_drop_kmh", "clips"]


def races() -> pd.DataFrame:
    s = pd.read_csv(R / "multi_rebased_mid" / "R" / "race_summary.csv")
    s = s[s.used]
    h = hindcast_2026.table(R / "fia_fix_calendar_c", R / "multi_rebased_mid/R/race_summary.csv")
    h = h.assign(event=h.event.map({v: k for k, v in hindcast_2026.NAMES.items()}).fillna(h.event))
    rules = yaml.safe_load((ROOT / "configs" / "rules_2026_races.yaml").read_text())
    key = lambda e: hindcast_2026.NAMES.get(e, e)  # noqa: E731
    out = s.merge(h[["event", "model_drop_kmh"]], on="event", how="left")
    out = out.assign(race_recharge_mj=[float(rules["events"][key(e)]["harvest_per_lap_j"]) / 1e6 for e in out.event],
                     quali_recharge_mj=[float(rules["qualifying"][key(e)]) / 1e6 for e in out.event],
                     model_call=lambda d: d.model_drop_kmh.ge(CLIP_KMH).map({True: "clip", False: "no clip"}),
                     clipped=lambda d: d.clip_share >= 0.5, wet_race=lambda d: d.event.isin(WET_RACES))
    out = out.assign(call_right=(out.model_call == "clip") == out.clipped)
    return out[["event", "date", "straight_m", "clean_laps", "drivers", "clip_share", "drop_kmh_median",
                "clipped", "model_drop_kmh", "model_call", "call_right", "race_recharge_mj",
                "quali_recharge_mj", "wet_race"]].round(4)


def laps(events: set) -> pd.DataFrame:
    s = pd.read_csv(R / "multi_rebased_mid" / "R" / "race_summary.csv")[["event", "date"]]
    per_lap = pd.concat([pd.read_csv(f) for f in sorted((R / "multi_rebased_mid" / "R").glob("*_R_per_lap.csv"))])
    per_lap = per_lap[per_lap.event.isin(events)]
    teams = pd.read_csv(R / "pu_clipping" / "teams_2026.csv")
    out = per_lap.merge(teams, on=["event", "driver"], how="left").merge(s, on="event")
    return out.assign(clips=out.flat_out_drop_kmh >= CLIP_KMH)[LAP_COLUMNS]


def forecasts() -> pd.DataFrame:
    rows = []
    for r in json.loads((ROOT / "predictions" / "2026" / "index.json").read_text())["races"]:
        c = r.get("calibrated") or {}
        rows.append({"event": r["event"], "made_utc": r["made_utc"], "status": "closed, not judged" if "closed" in r
                     else r["status"], "call": r.get("call"), "model_drop_kmh": r.get("model_drop_kmh"),
                     "p_clip": c.get("p_clip"), "real_clip_share": r.get("real_clip_share"),
                     "real_drop_kmh_median": r.get("real_drop_kmh_median"), "real_clean_laps": r.get("real_clean_laps"),
                     "right": r.get("right"), "note": r.get("note") or (r.get("closed") or {}).get("reason")})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rc = races()
    lp = laps(set(rc.event))
    if lp.team.isna().any():
        raise SystemExit("laps without a team; run scripts/team_map.py first")
    rc.to_csv(OUT / "races.csv", index=False)
    lp.to_csv(OUT / "laps.csv", index=False)
    pd.read_csv(R / "pu_clipping" / "team_excess.csv").round(4).to_csv(OUT / "teams.csv", index=False)
    forecasts().to_csv(OUT / "forecasts.csv", index=False)
    shutil.copy(ROOT / "docs" / "dataset_card.md", OUT / "README.md")
    # dataset-metadata.json beside it is Kaggle's; it is kept by hand, not written here.
    print(f"{len(rc)} races, {len(lp)} laps, {lp.driver.nunique()} drivers -> {OUT}")


if __name__ == "__main__":
    main()
