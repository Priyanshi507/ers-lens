import yaml

CFG = yaml.safe_load(open("configs/overtake_2026.yaml"))["events"]
RULES = yaml.safe_load(open("configs/rules_2026_races.yaml"))["events"]


def test_events_and_values_are_consistent():
    assert set(CFG) <= set(RULES) and len(CFG) == 20
    for name, e in CFG.items():
        assert e["detection_gap_s"] == 1.0, name
        assert e["curves"] in ("base", "rev1"), name
        prev = 0
        for lo, hi in e["alt_sectors"]:
            assert prev <= lo < hi <= e["centreline_m"], name
            prev = hi
        assert (e["alt_curve"] is None) == (not e["alt_sectors"]), name
        if e["detection_line_m"] is None:
            assert "detection_line" in e["tbc"], name
            continue
        assert 0 < e["detection_line_m"] < e["activation_line_m"] < e["centreline_m"], name


def test_values_read_from_two_documents():
    mex, abu = CFG["Mexico City Grand Prix"], CFG["Abu Dhabi Grand Prix"]
    assert (mex["detection_line_m"], mex["activation_line_m"], mex["centreline_m"]) == (3871, 4051, 4304)
    assert (abu["detection_line_m"], abu["activation_line_m"], abu["alt_sectors"]) == (5052, 5109, [[4300, 5000]])
