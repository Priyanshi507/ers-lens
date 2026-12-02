import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import speed_vs_clipping as sv  # noqa: E402


def synthetic(link: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    teams_speed = {f"t{i}": rng.normal(0, 3) for i in range(11)}
    traps, teams, clip = [], [], []
    for e in range(16):
        for t, s in teams_speed.items():
            v = s + rng.normal(0, 1)
            for d in range(2):
                traps.append({"event": f"E{e}", "driver": f"{t}d{d}", "quali_trap_kmh": 330 + v + rng.normal(0, 0.3),
                              "race_trap_kmh": 320 + v})
                teams.append({"event": f"E{e}", "driver": f"{t}d{d}", "team": t, "maker": "Ferrari" if t in ("t0", "t1") else "X"})
            clip.append({"event": f"E{e}", "team": t, "excess": link * 0.02 * v + rng.normal(0, 0.03), "laps": 40})
    return pd.DataFrame(traps), pd.DataFrame(teams), pd.DataFrame(clip)


def test_centring_and_driver_floor():
    traps, teams, _ = synthetic(1.0)
    c = sv.centred_team_speed(traps, teams, "quali_trap_kmh")
    assert np.allclose(c.groupby("event").speed_excess.median().abs().max(), 0, atol=3)
    few = traps[~((traps.event == "E0") & (traps.driver.str.startswith(("t0", "t1", "t2", "t3", "t4", "t5", "t6"))))]
    assert "E0" not in set(sv.centred_team_speed(few, teams, "quali_trap_kmh").event)


def test_a_real_link_is_found_and_none_is_not():
    s, pairs, season = sv.analyse(*synthetic(1.0), draws=2000)
    assert s["SP1"]["held"] and s["SP2"]["held"] and s["teams"] == 11 and len(pairs) == 176
    none, _, _ = sv.analyse(*synthetic(0.0), draws=2000)
    assert not none["SP2"]["held"]


def test_permutation_p_is_one_sided():
    rho, p = sv.spearman_perm(np.arange(11), np.arange(11)[::-1], draws=2000)
    assert rho == -1.0 and p > 0.99
