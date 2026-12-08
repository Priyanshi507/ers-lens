import sys

import pandas as pd

from erslens import overtake as ot

sys.path.insert(0, "scripts")
import overtake_audit as oa  # noqa: E402

T0 = pd.Timestamp("2026-11-01T20:00:00Z")
at = lambda s: T0 + pd.Timedelta(s, unit="s")  # noqa: E731


def race(follow_gap, pit_lap=4):
    """Car 1 leads, car 2 runs follow_gap seconds behind; 90 s laps, lines 85 s and 87 s into each lap."""
    rows = []
    for number, offset in ((1, 0.0), (2, follow_gap)):
        for lap in range(1, 7):
            start = 90.0 * (lap - 1) + offset
            rows.append({"driver_number": number, "lap": lap, "line": at(start), "t_det": at(start + 85),
                         "t_act": at(start + 87), "pit_out": False, "pit_in": number == 2 and lap == pit_lap})
    return pd.DataFrame(rows)


MESSAGES = [{"date": at(100).isoformat(), "message": "OVERTAKE ENABLED"},
            {"date": at(300).isoformat(), "message": "SAFETY CAR DEPLOYED"},
            {"date": at(400).isoformat(), "message": "OVERTAKE ENABLED"}]


def test_eligibility_follows_gap_enabling_and_clean_laps():
    c = race(0.7)
    intervals = ot.enabled_intervals(MESSAGES, end=at(1000))
    got = oa.eligibility(c, intervals, 1.0).set_index(["driver_number", "lap"])
    # Lap 1 is left out; laps 3 and 4 straddle the Safety Car; car 2 pits on lap 4, so laps 3 and 4
    # are not clean for it either; lap 6 has no next lap.
    assert got.loc[2, "eligible"].tolist() == [False, True, False, False, True, False]
    assert not got.loc[1, "eligible"].any()
    assert got.loc[(2, 2), "gap_s"] == 0.7 and got.loc[(2, 2), "gap_line_s"] == 0.7
    assert oa.v2_violations(oa.eligibility(c, intervals, 1.0), MESSAGES) == 0
    assert oa.v1_differences(oa.eligibility(c, intervals, 1.0)).max() < 1e-9


def test_v2_counts_a_stretch_the_messages_disable():
    c = oa.eligibility(race(0.7, pit_lap=None), [(at(0), at(1000))], 1.0)
    assert c.set_index("lap").query("driver_number == 2").loc[3, "eligible"]
    assert oa.v2_violations(c, MESSAGES) > 0


def test_no_eligibility_beyond_the_detection_gap():
    c = oa.eligibility(race(1.3), ot.enabled_intervals(MESSAGES, end=at(1000)), 1.0)
    assert c["usable"].any() and not c["eligible"].any()
