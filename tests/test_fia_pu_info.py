import sys

import yaml

sys.path.insert(0, "scripts")
import fia_pu_info as f  # noqa: E402


def test_every_race_has_a_document_name():
    rules = yaml.safe_load(open(f.ROOT / "configs" / "rules_2026_races.yaml"))
    assert set(f.EVENTS) == set(rules["events"])
    assert len(set(f.EVENTS.values())) == len(f.EVENTS)
    assert f.URL.format("abu_dhabi").endswith("/2026_abu_dhabi_grand_prix_-_power_unit_information.pdf")
