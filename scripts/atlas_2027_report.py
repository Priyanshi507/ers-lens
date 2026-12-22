"""Reported (not judged) numbers and the figure for the 2027 observability atlas, written after its verdicts.

    python scripts/atlas_2027_report.py     # results/atlas_2027/report.json, docs/atlas_2027.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import atlas  # noqa: E402
import atlas_2027 as a27  # noqa: E402
from atlas_report import PLACES, SAME_SPEED_KMH  # noqa: E402

LIMIT_J = 5e3   # this close to empty or full counts as reaching it


def same_laps() -> dict:
    """How many identical and how many different neighbouring laps ever reach empty or full."""
    n = touching = other = other_touching = 0
    for curve in a27.CURVES:
        for event in atlas.CIRCUITS:
            z = np.load(a27.levels_path(event, curve))
            v, q = z["speed_kmh"], z["charge_j"]
            at_limit = (q.min(axis=1) < LIMIT_J) | (q.max(axis=1) > a27.LEVELS_J[-1] - LIMIT_J)
            same = np.abs(np.diff(v, axis=0)).max(axis=1) < SAME_SPEED_KMH
            reach = at_limit[:-1] | at_limit[1:]
            n += int(same.sum())
            touching += int((same & reach).sum())
            other += int((~same).sum())
            other_touching += int((~same & reach).sum())
    return {"same_lap_pairs": n, "of_them_reaching_empty_or_full": touching,
            "different_lap_pairs": other, "of_those_reaching_empty_or_full": other_touching}


def report(table: pd.DataFrame) -> dict:
    out = same_laps()
    shares = [c for c in table if c.endswith("_share")]
    out["blind_mj_sum_2026"] = float(table.drop_duplicates("circuit").blind_2026_mj.sum())
    for curve, t in table.groupby("curve"):
        wider = t.blind_2027_mj / (a27.LEVELS_J[-1] / 1e6) > t.blind_2026_mj / 4.0
        out[curve] = {"blind_mj_sum": float(t.blind_2027_mj.sum()),
                      "circuits_with_larger_blind_share_of_window": int(wider.sum()),
                      "blind_circuits_per_pair": (t[shares] < atlas.MIN_SHARE).sum().tolist(),
                      "low_not_visible": t.circuit[~t.low_visible].tolist()}
        for d in atlas.SENSITIVITY_KMH:
            b1 = b2 = 0
            for event in atlas.CIRCUITS:
                z, now = np.load(a27.levels_path(event, curve)), atlas.load_levels(event)
                s = atlas.pair_shares(z["distance_m"], z["speed_kmh"], d)
                b1 += a27.blind_mj(s) > a27.blind_mj(atlas.pair_shares(now["distance_m"], now["speed_kmh"], d))
                b2 += bool((s[list(a27.LOW_PAIRS)] >= atlas.MIN_SHARE).all())
            out[curve][f"at_{d:g}kmh"] = {"B1": int(b1), "B2": int(b2)}
    return out


def figure(table: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = table.pivot(index="circuit", columns="curve", values="blind_2027_mj")
    w["now"] = table.drop_duplicates("circuit").set_index("circuit").blind_2026_mj
    w = w.sort_values(["t280", "none", "now"])
    y = np.arange(len(w))
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.barh(y, (w.t280 - w.none).clip(lower=0.0), left=w.none, height=0.5, color="#b35806", alpha=0.35, lw=0,
            label="2027, between the two assumed power curves")
    ax.scatter(w.none, y, marker="|", s=110, lw=2, color="#b35806", zorder=3)
    ax.scatter(w.t280, y, marker="|", s=110, lw=2, color="#b35806", zorder=3)
    ax.scatter(w.now, y, s=34, color="#2166ac", zorder=4, label="2026")
    ax.set_yticks(y, [PLACES.get(c, c.replace(" Grand Prix", "")) for c in w.index])
    ax.set_xlim(-0.1, 4.0)
    ax.set_xlabel("Battery range where neighbouring charge levels look nearly the same (MJ)")
    ax.set_title("Under the 2027 rules, more of the battery range is hidden at most circuits", loc="left",
                 fontsize=9.5)
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    table = pd.read_csv(a27.OUT / "atlas_2027.csv")
    out = report(table)
    (a27.OUT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    figure(table, atlas.ROOT / "docs" / "atlas_2027.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
