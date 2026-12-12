"""Power-unit elements used by each car through 2026, and the new ones between two FIA documents.

The counts are the FIA Technical Delegate's, in configs/pu_elements_2026.yaml. A rise between two
documents says a new element was first used in that window; it does not say why, so these are weak
labels for the power-unit health monitor (research log 2026-12-12).
"""
from pathlib import Path

import pandas as pd
import yaml

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pu_elements_2026.yaml"


def load(path: Path = CONFIG) -> pd.DataFrame:
    """One row per document, seat and element: event, round, issued, seat, team, driver, element, used."""
    cfg = yaml.safe_load(open(path))
    rows = []
    for event, e in cfg["events"].items():
        drivers = cfg["seats"] | e.get("drivers", {})
        for seat, counts in e["used"].items():
            for element, used in zip(cfg["elements"], counts):
                rows.append({"event": event, "round": e["round"], "issued": e["issued"], "seat": seat,
                             "team": seat.split("/")[0], "driver": drivers[seat], "element": element,
                             "used": used})
    return pd.DataFrame(rows).sort_values(["round", "seat", "element"], ignore_index=True)


def new_elements(used: pd.DataFrame) -> pd.DataFrame:
    """Elements first used between consecutive documents, one row per seat, element and window.

    The window runs from one document (from_event) to the next (to_event): the rest of that weekend
    and the run-up to the next race. driver is who drove the seat at from_event.
    """
    wide = used.pivot_table(index=["seat", "element"], columns="round", values="used")
    rounds = list(wide.columns)
    names = used.drop_duplicates("round").set_index("round")
    drivers = used.drop_duplicates(["round", "seat"]).set_index(["round", "seat"])["driver"]
    out = []
    for a, b in zip(rounds, rounds[1:]):
        diff = (wide[b] - wide[a]).astype(int)
        for (seat, element), n in diff[diff != 0].items():
            out.append({"from_event": names.at[a, "event"], "to_event": names.at[b, "event"],
                        "from_round": a, "seat": seat, "driver": drivers[(a, seat)],
                        "element": element, "new": n})
    return pd.DataFrame(out)
