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
import raceweek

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
    return tidy(per_lap.merge(s, on="event"), teams)


def tidy(per_lap: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    out = per_lap.merge(teams, on=["event", "driver"], how="left")
    # Rounded so the file is byte-identical on every machine (raw floats differ in the last digit).
    out = out.round({"lap_time_s": 3, "top_speed_kmh": 3, "end_speed_kmh": 3, "flat_out_drop_kmh": 3})
    return out.assign(clips=out.flat_out_drop_kmh >= CLIP_KMH)[LAP_COLUMNS]


def late_laps() -> pd.DataFrame:
    """The judged forecast races, apart from laps.csv: races.csv and teams.csv cover the first 16 races only."""
    parts = [pd.read_csv(raceweek.per_lap_file(2026, r["event"])).assign(date=lambda d: race_date(d.event.iloc[0]))
             for r in raceweek.judged(2026, None)]
    return tidy(pd.concat(parts), pd.read_csv(R / "pu_clipping" / "raceweek_2026" / "teams.csv"))


def race_date(event: str) -> str:
    return pd.read_csv(raceweek.per_lap_file(2026, event).parent / "race_summary.csv").set_index("event").date[event]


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


COLUMNS = {
    "races.csv": ("One row per race: real clipping, the model's call, the FIA's energy limits.", {
        "event": "Grand Prix name", "date": "race date", "straight_m": "length of the longest full-throttle straight measured (m)",
        "clean_laps": "race laps that passed the quality checks", "drivers": "drivers with clean laps",
        "clip_share": "share of clean laps whose full-throttle speed loss is 3 km/h or more",
        "drop_kmh_median": "median full-throttle speed loss over clean laps (km/h)",
        "clipped": "clip_share is 0.5 or more", "model_drop_kmh": "speed loss the physics model gives from the qualifying lap, calculated after the race (km/h)",
        "model_call": "clip if model_drop_kmh is 3 or more", "call_right": "model_call matches clipped",
        "race_recharge_mj": "FIA maximum recharge per lap, race, Overtake not active (MJ)",
        "quali_recharge_mj": "FIA maximum recharge per lap, qualifying (MJ)", "wet_race": "race ran partly wet"}),
    "laps.csv": ("One row per clean race lap of the 16 races in races.csv, with team and power unit maker.", {
        "event": "Grand Prix name", "date": "race date", "driver": "three-letter driver code",
        "team": "Jolpica constructor id at that race", "team_name": "constructor name", "maker": "power unit maker",
        "lap": "number of the lap in which the row starts", "lap_time_s": "time from the slowest corner to the same corner one lap later (s), not the official lap time", "top_speed_kmh": "highest speed on the straight at full throttle (km/h)",
        "end_speed_kmh": "speed at the end of the full-throttle run (km/h)",
        "flat_out_drop_kmh": "speed lost while still at full throttle (km/h)", "clips": "flat_out_drop_kmh is 3 or more"}),
    "late_laps.csv": ("Clean race laps of Mexico City, Las Vegas and Abu Dhabi, the forecast races; columns as in laps.csv.", {}),
    "teams.csv": ("One row per team over the 16 races in races.csv: how much more or less often its cars clipped than the field.", {
        "team": "Jolpica constructor id", "excess": "team clip share minus the field's at the same race, mean over races",
        "lo": "95% interval, lower end (races resampled)", "hi": "95% interval, upper end",
        "races": "races with at least 5 clean laps for the team", "maker": "power unit maker", "name": "constructor name"}),
    "forecasts.csv": ("Calls made by the live race-week pipeline, with the measured outcome.", {
        "event": "Grand Prix name", "made_utc": "when the call was published", "status": "predicted, or closed, not judged",
        "call": "clip or no clip", "model_drop_kmh": "model speed loss (km/h)", "p_clip": "calibrated probability of clipping (from Abu Dhabi on)",
        "real_clip_share": "measured share of clean laps that clip", "real_drop_kmh_median": "measured median speed loss (km/h)",
        "real_clean_laps": "clean laps measured", "right": "call matched the measurement", "note": "timing or reason not judged"}),
}


COLUMNS["late_laps.csv"] = (COLUMNS["late_laps.csv"][0], COLUMNS["laps.csv"][1])


def kaggle_metadata(card: str) -> dict:
    """isPrivate must be explicit: a metadata update without it makes a dataset public. The dataset was
    made public on 2026-12-07, and Kaggle cannot make a public dataset private again.
    The licence name is the one Kaggle stores for it (read back 2026-12-07). It is CC BY-NC-SA because
    OpenF1 and Jolpica data are, and share-alike carries over to data derived from them."""
    return {"title": "F1 2026 battery clipping, measured lap by lap",
            "subtitle": "Full-throttle speed loss of 9,527 race laps, with teams and FIA energy limits",
            "id": "zenithbyte/f1-2026-battery-clipping", "isPrivate": False,
            "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
            "keywords": ["energy", "sports", "automobiles and vehicles", "time series analysis"],
            "expectedUpdateFrequency": "monthly",
            "userSpecifiedSources": "OpenF1 (Formula 1 live timing), Jolpica race results, FIA Power Unit Information documents",
            "description": card,
            "resources": [{"path": f, "description": d,
                           "schema": {"fields": [{"name": c, "description": t} for c, t in cols.items()]}}
                          for f, (d, cols) in COLUMNS.items()]}


def cover(rc: pd.DataFrame, path: Path):
    """Kaggle's CLI crops the cover to 560 x 280 px from the top left (thumbnail: the middle square),
    so it is drawn at exactly that size: real clip share of each race, highest first, no text."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = rc.sort_values("clip_share", ascending=False)
    fig = plt.figure(figsize=(5.6, 2.8), dpi=100, facecolor="#15171c")
    ax = fig.add_axes((0.04, 0.1, 0.92, 0.8), facecolor="#15171c")
    ax.bar(range(len(r)), r.clip_share.clip(lower=0.015), width=0.72,
           color=["#e8453c" if c else "#5b8db8" for c in r.clipped])
    ax.set_ylim(0, 1.02)
    ax.axis("off")
    fig.savefig(path, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rc = races()
    lp, late = laps(set(rc.event)), late_laps()
    if lp.team.isna().any() or late.team.isna().any():
        raise SystemExit("laps without a team; run scripts/team_map.py first")
    rc.to_csv(OUT / "races.csv", index=False)
    lp.to_csv(OUT / "laps.csv", index=False)
    late.to_csv(OUT / "late_laps.csv", index=False)
    pd.read_csv(R / "pu_clipping" / "team_excess.csv").round(4).to_csv(OUT / "teams.csv", index=False)
    forecasts().to_csv(OUT / "forecasts.csv", index=False)
    shutil.copy(ROOT / "docs" / "dataset_card.md", OUT / "README.md")
    meta = kaggle_metadata((ROOT / "docs" / "dataset_card.md").read_text())
    for f, (_, cols) in COLUMNS.items():
        if list(pd.read_csv(OUT / f, nrows=0).columns) != list(cols):
            raise SystemExit(f"{f}: columns differ from their descriptions")
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    cover(rc, OUT / "dataset-cover-image.png")
    print(f"{len(rc)} races, {len(lp)} + {len(late)} laps, {lp.driver.nunique()} drivers -> {OUT}")


if __name__ == "__main__":
    main()
