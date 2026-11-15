"""Centre-of-mass experiment helpers on synthetic poses."""
import numpy as np
import pandas as pd
import pytest

from climbexp.com import SEGMENTS, LENGTH_FRACTIONS, compute_com, estimate_stature_px, find_static_intervals
from climbexp.schema import LANDMARK_NAMES, SKELETON_COLUMNS, LIMB_COLUMNS


def standing(scale=100.0):
    """Symmetric upright pose, x mirrored about 0, y down, in px."""
    p = {7: (-8, -170), 8: (8, -170), 11: (-20, -150), 12: (20, -150), 13: (-22, -120), 14: (22, -120),
         15: (-24, -95), 16: (24, -95), 17: (-25, -88), 18: (25, -88), 19: (-23, -86), 20: (23, -86),
         23: (-10, -100), 24: (10, -100), 25: (-10, -50), 26: (10, -50), 27: (-10, -5), 28: (10, -5),
         29: (-12, 0), 30: (12, 0), 31: (-2, 0), 32: (2, 0)}
    return {i: (x * scale / 100 + 500, y * scale / 100 + 800) for i, (x, y) in p.items()}


def skeleton(frames, detected=True, vis=1.0):
    rows = []
    for f, pose in enumerate(frames):
        for i, name in enumerate(LANDMARK_NAMES):
            x, y = pose.get(i, (500.0, 700.0))
            rows.append([f, f * 33.3, i, name, x, y, 0, 0, 0, vis if detected else np.nan, 1, (x - 500) / 400, (y - 700) / 400, 0.0, detected])
    return pd.DataFrame(rows, columns=SKELETON_COLUMNS)


@pytest.mark.parametrize("sex", ["male", "female"])
def test_mass_fractions_sum_to_one(sex):
    assert sum(spec[sex][0] for *_, spec in SEGMENTS) == pytest.approx(1.0, abs=2e-4)


def test_symmetric_pose_centres_and_undetected_is_nan():
    table = skeleton([standing()] * 3)
    table.loc[table.frame_idx == 2, "detected"] = False
    com = compute_com(table)
    assert com.com_x_px.iloc[0] == pytest.approx(500.0)
    assert 800 - 110 < com.com_y_px.iloc[0] < 800 - 80  # around the hips
    assert com.reliability.iloc[0] == 1.0
    assert np.isnan(com.com_x_px.iloc[2]) and np.isnan(com.reliability.iloc[2])


def test_reliability_drops_with_hidden_arm():
    table = skeleton([standing()])
    table.loc[table.landmark_id.isin([13, 15]), "visibility"] = 0.1
    rel = compute_com(table).reliability.iloc[0]
    assert rel == pytest.approx(1 - (0.0271 + 0.0162 + 0.0061), abs=1e-3)


def test_stature_from_exact_segment_lengths():
    height = 400.0
    pose = standing()
    for left, right, fraction in LENGTH_FRACTIONS.values():
        for a, b in (left, right):  # set each distal point straight below its proximal point
            pose[b] = (pose[a][0], pose[a][1] + fraction * height)
    est = estimate_stature_px(skeleton([pose] * 12))
    assert est["stature_px"] == pytest.approx(height, rel=1e-6)


def test_still_interval_ignores_hidden_limb():
    rows = []
    for f in range(60):
        t = f * 33.3
        moving = f >= 30
        for limb in ("LH", "RH", "LF", "RF"):
            x = 100 + (5 * (f - 30) if moving else 0)
            hidden_jitter = 40 * np.sin(f) if limb == "LH" else 0  # hidden hand guess jumps around
            vis = 0.1 if limb == "LH" else 0.9
            rows.append([f, t, limb, x + hidden_jitter, 300.0, 0, 0, 0, vis])
    limbs = pd.DataFrame(rows, columns=LIMB_COLUMNS)
    intervals = find_static_intervals(limbs, stature_px=400)
    assert len(intervals) == 1
    assert intervals.start_frame.iloc[0] == 0 and intervals.end_frame.iloc[0] < 30
    assert intervals.n_hidden_limb_frames.iloc[0] > 0
