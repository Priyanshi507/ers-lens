"""The short README: its numbers against the result files, its links against the repository."""
import json
import re
from pathlib import Path

import pandas as pd

PAGE = Path("README.md").read_text()
TEXT = " ".join(PAGE.split())
FINDINGS = Path("docs/findings.md").read_text()


def anchor(heading: str) -> str:
    return re.sub(r"[^a-z0-9 _-]", "", heading.lower().replace("*", "")).replace(" ", "-")


def test_it_stays_short():
    assert len(PAGE.split()) < 1000


def test_links_lead_somewhere():
    anchors = {anchor(h) for h in re.findall(r"^#+ (.+)$", FINDINGS, flags=re.M)}
    for link in re.findall(r"\]\((?!http)([^)]+)\)", PAGE):
        path, _, part = link.partition("#")
        assert Path(path).exists(), link
        assert not part or part in anchors, link
    for link in re.findall(r"\]\((?!http)([^)#]+)[^)]*\)", FINDINGS):
        assert (Path("docs") / link).exists(), link


def test_numbers():
    assert "2.53 MJ | 63%" in FINDINGS and "2.53 MJ, 63% of the 4 MJ window" in TEXT
    assert "correlation **0.98**" in FINDINGS and "19.6 kW" in FINDINGS and "correlates 0.98" in TEXT and "19.6 kW" in TEXT
    board = pd.read_csv("predictions/2026/scoreboard.csv")
    judged = board[board.right.notna()]
    assert f"right at {int(judged.right.astype(bool).sum())} of {len(judged)} judged races" in TEXT
    drops = pd.read_csv("results/power_fall/drops.csv")
    clips = drops.clip_share >= 0.5
    assert f"saying yes gets {int(clips.sum())}" in TEXT and f"On {len(drops)} earlier races" in TEXT


def test_blind_battery_numbers():
    score = json.loads(Path("results/blind_ev_tesla/score.json").read_text())
    sealed = json.loads(Path("results/blind_ev_tesla/sealed.json").read_text())["laps"]
    measured = pd.read_csv("results/blind_ev_tesla/measured.csv").set_index("lap").net_kwh
    assert f"Median error {score['EV1_median_error']:.1%}" in TEXT and f"{score['EV3_median_error_public']:.1%} when the speed" in TEXT
    assert score["EV1"] and score["EV3"] and not score["EV2"]
    for lap, m in measured.items():
        lo, mid, hi = sealed[str(lap)]["net_kwh"]
        assert f"| {lap} | {mid:.2f} kWh ({lo:.2f} to {hi:.2f}) | {m:.2f} kWh | {mid / m - 1:.1%} |" in FINDINGS
