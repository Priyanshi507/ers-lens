import yaml

from erslens.pu_elements import CONFIG, load, new_elements

CFG = yaml.safe_load(open(CONFIG))
USED = load()
NEW = new_elements(USED)


def test_every_document_has_every_seat_and_element():
    assert len(CFG["events"]) == 22 and len(CFG["seats"]) == 22
    rounds = [e["round"] for e in CFG["events"].values()]
    assert rounds == list(range(2, 24))
    for name, e in CFG["events"].items():
        assert list(e["used"]) == list(CFG["seats"]), name
        assert all(len(c) == 7 and all(isinstance(x, int) and 1 <= x <= 9 for x in c)
                   for c in e["used"].values()), name


def test_counts_only_rise_except_the_documented_reattribution():
    moved = {(r["event"], r["element"], r["from"]): r["to"] for r in CFG["reattributed"]}
    falls = NEW[NEW["new"] < 0]
    assert len(falls) == len(moved) == 1
    for _, f in falls.iterrows():
        to = moved[(f["to_event"], f["element"], f["seat"])]
        rise = NEW[(NEW["to_event"] == f["to_event"]) & (NEW["seat"] == to) & (NEW["element"] == f["element"])]
        assert rise["new"].tolist() == [1] and f["new"] == -1


def test_values_read_from_two_documents():
    def row(event, seat):
        return CFG["events"][event]["used"][seat]
    assert row("Japan", "red_bull/6") == [2, 2, 2, 2, 3, 3, 2]
    assert row("Abu Dhabi Grand Prix", "aston_martin/18") == [6, 7, 3, 5, 9, 8, 9]
    last = CFG["events"]["Abu Dhabi Grand Prix"]["used"].values()
    assert (sum(c[4] for c in last), sum(c[3] for c in last)) == (85, 69)


def test_stand_in_drivers_keep_the_seat_history():
    had = USED[(USED["seat"] == "red_bull/6") & (USED["element"] == "ICE")].set_index("event")
    assert had.at["Italian Grand Prix", "driver"] == "LAW" and had.at["Bahrain Grand Prix", "driver"] == "HAD"
    assert had["used"].is_monotonic_increasing


def test_new_elements_inside_a_weekend_reach_the_next_document():
    order = list(CFG["events"])
    for event, changes in CFG["in_weekend"].items():
        for c in changes:
            if event == "Australia":
                nxt = CFG["events"][order[0]]["used"][c["seat"]]
                assert all(nxt[CFG["elements"].index(el)] >= 2 for el in c["new"]), c
                continue
            window = NEW[(NEW["from_event"] == event) & (NEW["seat"] == c["seat"])]
            expected = set(c["new"]) - set(c.get("not_in_next", []))
            assert expected <= set(window["element"]), c
            assert not set(c.get("not_in_next", [])) & set(window["element"]), c


def test_incidents_name_real_seats_and_events():
    inc = yaml.safe_load(open(CONFIG.parent / "pu_incidents_2026.yaml"))["incidents"]
    assert len({i["id"] for i in inc}) == len(inc) == 20
    for i in inc:
        assert i["seat"] in CFG["seats"] and i["event"] in CFG["events"], i["id"]
        assert i["grade"] in ("A", "B") and i["source"].startswith("https://"), i["id"]
    grade_a = [i for i in inc if i["grade"] == "A" and i["in_race"]]
    assert len(grade_a) == 10
    assert sorted(i["id"] for i in grade_a if not i.get("monitorable", True)) == ["mex-alo", "mex-str"]


def test_a2_tests_only_races_the_pilot_never_used():
    health = yaml.safe_load(open(CONFIG.parent / "pu_health_2026.yaml"))
    inc = {i["id"]: i for i in yaml.safe_load(open(CONFIG.parent / "pu_incidents_2026.yaml"))["incidents"]}
    pilot = {r["event"] for r in health["races"]}
    test = [r["event"] for r in health["a2"]["test_races"]]
    assert len(set(test)) == len(test) == 16 and not pilot & set(test)
    assert set(test) | pilot == set(CFG["events"]) | {"Australia"}
    monitored = {k for k, i in inc.items() if i["grade"] == "A" and i["in_race"] and i["event"] in test
                 and i.get("monitorable", True)}
    assert set(health["a2"]["problem_lap"]) == set(health["a2"]["laps_completed"]) == monitored
    for k, rule in health["a2"]["problem_lap"].items():
        done = health["a2"]["laps_completed"][k]
        assert rule == "after_last_classified" or done <= rule <= done + 1, k


def test_incident_windows_match_the_documents():
    inc = yaml.safe_load(open(CONFIG.parent / "pu_incidents_2026.yaml"))["incidents"]
    order = list(CFG["events"])
    for i in inc:
        k = order.index(i["event"])
        for key, event in (("next_window", order[k]), ("window_after", order[k + 1])):
            w = NEW[(NEW["from_event"] == event) & (NEW["seat"] == i["seat"]) & (NEW["new"] > 0)]
            assert sorted(w["element"]) == sorted(i[key]), (i["id"], key)
