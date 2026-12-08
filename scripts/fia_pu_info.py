"""Download each 2026 race's FIA "Power Unit Information" document, and the Sporting Regulations,
into data/fia_pu_info/, and zip them.

The Overtake values (Detection Gap, Detection Line, Activation Line) and the energy limits sit in a
table whose extracted text loses its layout, so they are read on the rendered pages, not from text.

    python scripts/fia_pu_info.py
"""
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "fia_pu_info"
URL = "https://www.fia.com/system/files/decision-document/2026_{}_grand_prix_-_power_unit_information.pdf"
SPORTING = ("https://www.fia.com/system/files/documents/"
            "fia_2026_f1_regulations_-_section_b_sporting_-_iss_09_-_2026-10-01.pdf")

# Keys as in configs/rules_2026_races.yaml; values as the FIA names its documents.
EVENTS = {
    "Australia": "australian", "China": "chinese", "Japan": "japanese", "Bahrain Grand Prix": "bahrain",
    "Miami": "miami", "Canada": "canadian", "Monaco Grand Prix": "monaco",
    "Barcelona Grand Prix": "barcelona-catalunya", "Austria": "austrian", "British Grand Prix": "british",
    "Belgium": "belgian", "Hungarian Grand Prix": "hungarian", "Dutch Grand Prix": "dutch",
    "Italian Grand Prix": "italian", "Spanish Grand Prix": "spanish", "Azerbaijan Grand Prix": "azerbaijan",
    "Singapore Grand Prix": "singapore", "United States Grand Prix": "united_states",
    "Mexico City Grand Prix": "mexico_city", "Las Vegas Grand Prix": "las_vegas",
    "Qatar Grand Prix": "qatar", "Abu Dhabi Grand Prix": "abu_dhabi",
}


def fetch(url: str, path: Path) -> str:
    if path.exists():
        return "cached"
    res = requests.get(url, timeout=120, headers={"User-Agent": "ers-lens research"})
    if res.status_code != 200 or not res.content.startswith(b"%PDF"):
        return f"failed ({res.status_code})"
    path.write_bytes(res.content)
    return "downloaded"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"Section B Iss 09": (SPORTING, OUT / "section_b_iss_09.pdf")}
    jobs |= {event: (URL.format(slug), OUT / f"{slug}.pdf") for event, slug in EVENTS.items()}
    failed = []
    for name, (url, path) in jobs.items():
        status = fetch(url, path)
        print(f"{name:26s} {status}")
        if status.startswith("failed"):
            failed.append(name)
    with zipfile.ZipFile(OUT / "pu_info_2026.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for pdf in sorted(OUT.glob("*.pdf")):
            z.write(pdf, pdf.name)
    print(f"{len(jobs) - len(failed)} of {len(jobs)} documents -> {OUT / 'pu_info_2026.zip'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
