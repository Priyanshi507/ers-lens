"""The observability atlas's reported (not judged) numbers and its figure.

atlas.py holds the registered verdicts and stays as it was before the first solve. This script was written
after them: everything it adds is descriptive.

    python scripts/atlas_report.py     # results/atlas/report.json, docs/atlas.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import atlas  # noqa: E402

GAUGE_RACES = ["China", "Hungarian Grand Prix", "Japan"]
PAIRS = [f"{i / 2:g}–{(i + 1) / 2:g}" for i in range(8)]
SAME_SPEED_KMH = 0.01
PLACES = {"British Grand Prix": "Britain", "Hungarian Grand Prix": "Hungary", "Italian Grand Prix": "Italy",
          "Spanish Grand Prix": "Spain (Madrid)"}


def pair_rows(event: str) -> list[dict]:
    lv = atlas.load_levels(event)
    gap = np.abs(np.load(atlas.ROOT / lv["source"])["gap_s"])
    shares = atlas.pair_shares(lv["distance_m"], lv["speed_kmh"], atlas.DELTA_KMH)
    widest = np.abs(np.diff(lv["speed_kmh"], axis=0)).max(axis=1)
    lap_diff = np.abs(np.diff(lv["lap_s"]))
    return [{"circuit": event, "pair": i, "share": float(shares[i]), "visible": bool(shares[i] >= atlas.MIN_SHARE),
             "same_lap": bool(widest[i] < SAME_SPEED_KMH),
             # Two laps whose times agree within their optimality gaps may be two answers to one problem.
             "within_solver_gap": bool(lap_diff[i] <= gap[i] + gap[i + 1])} for i in range(8)]


def verdict_counts(delta_kmh: float, unsure: frozenset = frozenset()) -> dict:
    """P1 and P2 counts at another speed threshold, with the pairs in `unsure` taken as no difference."""
    p1 = p2 = 0
    for event in atlas.CIRCUITS:
        lv = atlas.load_levels(event)
        s = atlas.pair_shares(lv["distance_m"], lv["speed_kmh"], delta_kmh)
        s = np.array([0.0 if (event, i) in unsure else x for i, x in enumerate(s)])
        p1 += s[list(atlas.ENDS)].mean() > s[list(atlas.MIDDLE)].mean()
        p2 += bool((s[list(atlas.MIDDLE)] < atlas.MIN_SHARE).any())
    return {"P1_count": int(p1), "P2_count": int(p2)}


def spearman(x, y) -> float:
    return round(float(pd.Series(list(x)).corr(pd.Series(list(y)), method="spearman")), 3)


def report() -> tuple[dict, pd.DataFrame]:
    table = pd.read_csv(atlas.OUT / "atlas.csv")
    pairs = pd.DataFrame([r for e in atlas.CIRCUITS for r in pair_rows(e)])
    rules = yaml.safe_load((atlas.ROOT / "configs" / "rules_2026_races.yaml").read_text())["events"]
    length_km = [float(np.load(atlas.ROOT / s)["length_m"]) / 1e3 for s in table.source]
    limit_mj = [float(rules[e]["harvest_per_lap_j"]) / 1e6 for e in table.circuit]
    new = table[~table.circuit.isin(GAUGE_RACES)]
    unsure = pairs[pairs.visible & pairs.within_solver_gap]
    out = {
        "new_circuits": {"n": len(new), "P1_count": int(new.ends_above_middle.sum()),
                         "P2_count": int(new.middle_pair_invisible.sum())},
        "sensitivity": {f"{d:g}kmh": verdict_counts(d) for d in atlas.SENSITIVITY_KMH},
        "blind_circuits_per_pair": {PAIRS[i]: int((~pairs[pairs.pair == i].visible).sum()) for i in range(8)},
        "blind_pairs": int((~pairs.visible).sum()),
        "blind_pairs_same_lap": int((~pairs.visible & pairs.same_lap).sum()),
        "visible_pairs_within_solver_gap": [[r.circuit, PAIRS[r.pair]] for r in unsure.itertuples()],
        "without_those_pairs": verdict_counts(atlas.DELTA_KMH, frozenset(zip(unsure.circuit, unsure.pair))),
        "visible_pairs_vs_length_spearman": spearman(table.visible_pairs, length_km),
        "visible_pairs_vs_recharge_per_km_spearman":
            spearman(table.visible_pairs, np.array(limit_mj) / np.array(length_km)),
    }
    return out, pairs


def figure(pairs: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    share = pairs.pivot(index="circuit", columns="pair", values="share") * 100
    blind = (~pairs.pivot(index="circuit", columns="pair", values="visible")).sum(axis=1)
    order = sorted(share.index, key=lambda c: (blind[c], -share.loc[c].mean()))
    share = share.loc[order]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=55, aspect="auto")
    for y, c in enumerate(order):
        for x in range(8):
            s = share.loc[c, x]
            hidden = s < atlas.MIN_SHARE * 100
            if hidden:
                ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, fc="#f3ddc7", ec="#b35806", hatch="////", lw=0))
            ax.text(x, y, "<5" if hidden and s >= 4.5 else f"{s:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if s > 33 else "#222222",
                    bbox={"fc": "#f3ddc7", "ec": "none", "pad": 1.2} if hidden else None)
    ax.set_xticks(range(8), PAIRS)
    ax.set_yticks(range(len(order)), [PLACES.get(c, c.replace(" Grand Prix", "")) for c in order])
    ax.set_xticks(np.arange(-.5, 8), minor=True)
    ax.set_yticks(np.arange(-.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Neighbouring battery levels compared (MJ, at the slowest corner)")
    n = int((~pairs[pairs.pair == 5].visible).sum())
    ax.set_title(f"On the fastest model laps, a low battery shows at every circuit;\n"
                 f"between 2.5 and 3 MJ, {n} of {len(order)} circuits are blind",
                 loc="left", fontsize=9.5, pad=24)
    ax.legend(handles=[Patch(fc="#f3ddc7", ec="#b35806", hatch="////", lw=0, label="Blind: under 5% of the lap")],
              loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, borderaxespad=0.2)
    fig.colorbar(im, ax=ax, pad=0.02, shrink=0.6, label="Share of the lap where speeds differ by 2 km/h or more (%)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    out, pairs = report()
    (atlas.OUT / "report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    figure(pairs, atlas.ROOT / "docs" / "atlas.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
