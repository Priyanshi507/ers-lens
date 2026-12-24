"""Numbers in the README that a laptop can reproduce in seconds are recomputed here, so a stale
number fails the tests (finding 2's had been stale since 2026-10-02; research log, 2026-11-13)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

README = Path("docs/findings.md").read_text()
ENV = {"PYTHONPATH": "src:scripts"}


def run(*args) -> str:
    import os

    return subprocess.run([sys.executable, *args], capture_output=True, text=True, check=True,
                          env={**os.environ, **ENV}).stdout


@pytest.mark.parametrize("ice,cda,row", [(0.10, 0.20, "| ±10% | ±20% |"), (0.05, 0.10, "| ±5% | ±10% |"),
                                         (0.02, 0.05, "| ±2% | ±5% |")])
def test_finding_1_spread(ice, cda, row, tmp_path):
    out = run("scripts/identifiability_demo.py", "--max-ice-change", str(ice), "--max-cda-change", str(cda),
              "--out", str(tmp_path))
    got = float(re.search(r"spread ([\d.]+) MJ", out).group(1))
    claimed = float(re.search(re.escape(row) + r" ([\d.]+) MJ", README).group(1))
    assert got == claimed


def test_finding_2_validation():
    sys.path.insert(0, "scripts")
    from energy_validate import run as validate, summarise

    s = summarise(validate(40, 6, 0))
    text = README[README.index("### 2."):README.index("### 3.")]
    assert f"correlation **{s['corr']:.2f}**" in text
    assert f"mean error **{s['mae_kw']:.1f} kW** on a {s['true_mean_kw']} kW mean" in text
    assert f"{s['measurable_clip_laps']} of clipping laps measurable" in text
    assert s["false_positive_laps"] == 0 and "no false detections" in text


def test_lift_coast_claims():
    import pandas as pd

    r = pd.read_csv("results/fia_fix_calendar_lc/runs.csv")
    p = r.pivot_table(index="event", columns="cap_kw", values=["coast_mj", "superclip_mj"])
    used = p.coast_mj[250] >= 0.05
    assert used.sum() == 17 and (p.coast_mj[350] < p.coast_mj[250])[used].all()
    assert (p.superclip_mj[350] > p.superclip_mj[250]).sum() == 17
    assert round(p.coast_mj[250].sum(), 1) == 14.5 and round(p.coast_mj[350].sum(), 1) == 9.8
    assert round(p.superclip_mj[250].sum(), 1) == 31.9 and round(p.superclip_mj[350].sum(), 1) == 42.2
    a, b = (pd.read_csv(f).set_index("event").direction for f in ("results/forecast_2027.csv", "results/forecast_2027_lc.csv"))
    assert (a == b.reindex(a.index)).all()
    q = (1 - p.coast_mj[350] / p.coast_mj[250])[used] * 100
    assert (round(q.min()), round(q.median()), round(q.max())) == (12, 31, 49)
    assert (round(p.coast_mj[250][used].min(), 2), round(p.coast_mj[250].max(), 2)) == (0.15, 1.71)


def test_real_coast_claims():
    import glob

    import pandas as pd

    laps = [pd.read_csv(f) for f in sorted(glob.glob("results/multi_rebased_mid/R/*_per_lap.csv"))]
    assert round(pd.concat(laps).lap_coast_events.gt(0).mean() * 100, 1) == 9.3
    shares = {d.event.iloc[0]: d.lap_coast_events.gt(0).mean() for d in laps}
    used = [s for e, s in shares.items() if e != "British Grand Prix"]
    assert (round(min(used) * 100), round(max(used) * 100)) == (3, 23)
    assert all(d.lap_coast_m.median() == 0 for d in laps)


def test_qualifying_claims():
    import sys
    from pathlib import Path

    sys.path.insert(0, "scripts")
    from quali_test import table, verdicts

    t = table(Path("results/quali_push"), Path("results/quali_neutral"), Path("results/fia_fix_calendar_c"),
              Path("results/quali_real/Q/race_summary.csv"), Path("results/multi_rebased_mid/R/race_summary.csv"))
    v = verdicts(t)
    assert len(t) == 11 and [v[k][0] for k in ("QL1", "QL2", "QL3", "QL4")] == [False, False, False, True]
    assert v["QL1"][1].startswith("Spearman 0.45") and v["QL2"][1].startswith("median ratio 1.94")
    assert v["QL3"][1] == "push 0.45 against control 0.60" and v["QL4"][1] == "sign right at 6 of 7 races"


def test_atlas_claims():
    import json

    import pandas as pd

    text = README[README.index("### 14."):README.index("### Performance")]
    summary = json.loads(Path("results/atlas/summary.json").read_text())
    report = json.loads(Path("results/atlas/report.json").read_text())
    bound = pd.read_csv("results/atlas/bound.csv")
    assert f"**Not held** ({summary['P1_ends_above_middle']})" in text and not summary["P1_held"]
    assert f"**Held** ({summary['P2_middle_pair_invisible']})" in text and summary["P2_held"]
    blind = list(report["blind_circuits_per_pair"].values())
    assert blind[:3] == [0, 0, 0]
    assert f"{blind[5]} of 20 circuits\nblind" in text or f"{blind[5]} of 20 circuits blind" in text
    assert f"{report['blind_pairs_same_lap']} of the {report['blind_pairs']} blind pairs" in text
    assert f"{bound.lap_pairs.sum():,} pairs" in text
    assert f"median {bound.field_mj.median():.2f} MJ" in text


def test_atlas_2027_claims():
    import json

    text = README[README.index("### 14."):README.index("### Performance")]
    v = json.loads(Path("results/atlas_2027/summary.json").read_text())
    r = json.loads(Path("results/atlas_2027/report.json").read_text())
    assert v["B1_held"] and v["B2_held"]
    assert f"circuits | {v['t280']['B1_blind_wider']} | {v['none']['B1_blind_wider']} | **Held**" in text
    assert f"circuits | {v['t280']['B2_low_visible']} | {v['none']['B2_low_visible']} | **Held**" in text
    assert f"In {r['same_lap_pairs']} of the 360 pairs" in text and r["of_them_reaching_empty_or_full"] == 0
    assert f"Of the {r['different_lap_pairs']} pairs that differ, {r['of_those_reaching_empty_or_full']} did" in text
