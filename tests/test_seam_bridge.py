import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from derate_analysis import boundary_offset, bridge_seam, longest_flat_out_run, roll_track  # noqa: E402
from erslens.ingest import load_track  # noqa: E402
from erslens.track import Track  # noqa: E402


def make(flat_mask):
    n = len(flat_mask)
    v = np.where(flat_mask, np.inf, 40.0)
    return Track("t", np.arange(n) * 5.0, v, np.zeros(n, dtype=bool))


def window(track):
    return longest_flat_out_run(roll_track(track, boundary_offset(track)), avoid_boundary=True)


def test_bridges_a_few_samples_at_the_line_only():
    m = np.ones(200, dtype=bool)
    m[60:80] = False      # a corner, never touched
    m[-3:] = False        # 15 m off throttle at the line
    t, gap = bridge_seam(make(m))
    flat = ~np.isfinite(t.v_limit_ms)
    assert gap == 15.0 and flat[-3:].all() and not flat[60:80].any()


def test_leaves_a_real_corner_at_the_line_alone():
    m = np.ones(200, dtype=bool)
    m[-14:] = False       # 70 m: a corner, not an artefact
    t, gap = bridge_seam(make(m))
    assert gap == 0.0 and not (~np.isfinite(t.v_limit_ms))[-14:].any()


def test_stored_tracks_qatar_and_hungary_get_their_main_straight_others_unchanged():
    changed = {}
    for f in sorted((ROOT / "results" / "tracks").glob("*.npz")):
        t = load_track(f)
        before, after = window(t), window(bridge_seam(t)[0])
        if before != after:
            changed[f.stem] = (before, after)
    assert set(changed) == {"Qatar Grand Prix", "Hungarian Grand Prix"}
    q = changed["Qatar Grand Prix"][1]
    assert 950 <= q[1] - q[0] <= 1050          # Lusail's main straight, about 1 km, measured whole
