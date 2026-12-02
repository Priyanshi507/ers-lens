"""Team and power unit maker of every driver at every race used in Y1-Y2, from Jolpica's race results.

    python scripts/team_map.py

Needs the network (Jolpica); answers are cached in data/cache/openf1. Writes results/pu_clipping/teams_2026.csv.
"""
from pathlib import Path

import pandas as pd
import yaml

from erslens.openf1 import jolpica

ROOT = Path(__file__).parents[1]
SUMMARY = ROOT / "results" / "multi_rebased_mid" / "R" / "race_summary.csv"
MAKERS = ROOT / "configs" / "power_units_2026.yaml"
OUT = ROOT / "results" / "pu_clipping" / "teams_2026.csv"


def maker_of(constructor: str, makers: dict) -> str | None:
    name = constructor.lower()
    hits = {m for m, words in makers.items() for w in words if w in name}
    return hits.pop() if len(hits) == 1 else None


def main(year: int = 2026):
    races = jolpica(f"{year}.json")["MRData"]["RaceTable"]["Races"]
    makers = yaml.safe_load(MAKERS.read_text())["makers"]
    summary = pd.read_csv(SUMMARY)
    rows = []
    for ev in summary[summary.used].itertuples():
        day = pd.Timestamp(ev.date)
        match = [r for r in races if abs((pd.Timestamp(r["date"]) - day).days) <= 1]
        if len(match) != 1:
            raise SystemExit(f"{ev.event}: no single Jolpica race within a day of {day.date()}")
        res = jolpica(f"{year}/{match[0]['round']}/results.json?limit=100")["MRData"]["RaceTable"]["Races"][0]
        for r in res["Results"]:
            c = r["Constructor"]
            rows.append({"event": ev.event, "driver": r["Driver"].get("code"), "team": c["constructorId"],
                         "team_name": c["name"], "maker": maker_of(c["name"], makers)})
    out = pd.DataFrame(rows)
    unknown = sorted(set(out.loc[out.maker.isna(), "team_name"]))
    if unknown:
        raise SystemExit(f"no maker for {unknown}: add a word from each name to {MAKERS.name}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.groupby(["maker", "team_name"]).driver.unique().to_string())
    print(f"{len(out)} driver-races, {out.team.nunique()} teams -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
