import csv
import hashlib
import sys

import pytest

sys.path.insert(0, "scripts")
import gauge_readings as gr  # noqa: E402


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(gr.COLUMNS)
        w.writerows(rows)


def row(driver="NOR", lap="5", displayed="62", unit="percent", clarity="clear", location="main straight"):
    return ["China", driver, lap, location, displayed, unit,
            "https://www.youtube.com/watch?v=x", "1:23", clarity, ""]


def test_gate_counts_only_clear_readings_and_distinct_drivers(tmp_path):
    p = tmp_path / "r.csv"
    drivers = ["NOR", "VER", "RUS", "LEC"]
    write(p, [row(driver=drivers[i % 4]) for i in range(15)] + [row(clarity="partial")])
    out = gr.check(p)
    assert (out["rows"], out["clear"], out["clear_drivers"]) == (16, 15, 4)
    assert out["gate_g0"] is True
    assert out["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


def test_gate_fails_with_too_few_drivers(tmp_path):
    p = tmp_path / "r.csv"
    write(p, [row(driver="NOR") for _ in range(20)])
    assert gr.check(p)["gate_g0"] is False


@pytest.mark.parametrize("bad", [row(driver="Norris"), row(lap="5a"), row(displayed="120"),
                                 row(unit="MJ"), row(clarity="maybe"),
                                 row(location="near the pit wall"), row(location="T5 to T6")])
def test_bad_rows_are_rejected(tmp_path, bad):
    p = tmp_path / "r.csv"
    write(p, [bad])
    with pytest.raises(ValueError):
        gr.check(p)


@pytest.mark.parametrize("place", ["T5", "T9A", "T5-T6", "T14-T1", "main straight"])
def test_location_vocabulary(tmp_path, place):
    p = tmp_path / "r.csv"
    write(p, [row(location=place)])
    assert gr.check(p)["rows"] == 1


def test_australia_is_not_a_g0_race_any_more(tmp_path):
    p = tmp_path / "r.csv"
    bad = row()
    bad[0] = "Australia"
    write(p, [bad])
    with pytest.raises(ValueError):
        gr.check(p)


def test_wrong_columns_are_rejected(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("driver,lap\nNOR,5\n", encoding="utf-8")
    with pytest.raises(ValueError):
        gr.check(p)
