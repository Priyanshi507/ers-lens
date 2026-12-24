"""The short README: its numbers against the result files, its links against the repository."""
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
