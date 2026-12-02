"""Team and power unit maker of every driver at every race measured, from Jolpica's race results.

    python scripts/team_map.py                       # the 16 races of Y1-Y2
    python scripts/team_map.py --raceweek --year 2027  # every judged race-week race of a season

Needs the network (Jolpica); answers are cached in data/cache/openf1.
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from erslens.openf1 import jolpica

ROOT = Path(__file__).parents[1]
SUMMARY = ROOT / "results" / "multi_rebased_mid" / "R" / "race_summary.csv"
OUT = ROOT / "results" / "pu_clipping"


def maker_of(constructor: str, makers: dict) -> str | None:
    name = constructor.lower()
    hits = {m for m, words in makers.items() for w in words if w in name}
    return hits.pop() if len(hits) == 1 else None


def hindcast_events() -> list[tuple[str, pd.Timestamp]]:
    summary = pd.read_csv(SUMMARY)
    return [(e.event, pd.Timestamp(e.date)) for e in summary[summary.used].itertuples()]


def raceweek_events(year: int) -> list[tuple[str, None]]:
    import raceweek

    return [(r["event"], None) for r in raceweek.judged(year, None)]


def teams_path(year: int, raceweek: bool) -> Path:
    return OUT / (f"raceweek_{year}" if raceweek else "") / ("teams.csv" if raceweek else f"teams_{year}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--raceweek", action="store_true", help="judged race-week races instead of the Y1-Y2 races")
    args = ap.parse_args()
    races = jolpica(f"{args.year}.json")["MRData"]["RaceTable"]["Races"]
    makers = yaml.safe_load((ROOT / "configs" / f"power_units_{args.year}.yaml").read_text())["makers"]
    rows = []
    for event, day in raceweek_events(args.year) if args.raceweek else hindcast_events():
        match = [r for r in races if (r["raceName"] == event if day is None
                                      else abs((pd.Timestamp(r["date"]) - day).days) <= 1)]
        if len(match) != 1:
            raise SystemExit(f"{event}: no single Jolpica race matches")
        res = jolpica(f"{args.year}/{match[0]['round']}/results.json?limit=100")["MRData"]["RaceTable"]["Races"][0]
        for r in res["Results"]:
            c = r["Constructor"]
            rows.append({"event": event, "driver": r["Driver"].get("code"), "team": c["constructorId"],
                         "team_name": c["name"], "maker": maker_of(c["name"], makers)})
    out = pd.DataFrame(rows, columns=["event", "driver", "team", "team_name", "maker"])
    unknown = sorted(set(out.loc[out.maker.isna(), "team_name"]))
    if unknown:
        raise SystemExit(f"no maker for {unknown}: add a word from each name to power_units_{args.year}.yaml")
    path = teams_path(args.year, args.raceweek)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out.groupby(["maker", "team_name"]).driver.unique().to_string())
    print(f"{len(out)} driver-races, {out.team.nunique()} teams -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
