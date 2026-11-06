"""Stance aggregation: hidden-most-of-the-time limbs still get one decision per stance."""
import numpy as np
import pandas as pd

from climbexp.stances import build_moves, build_stances, unknown_share
from climbexp.schema import LIMB_COLUMNS

S = 400.0
HOLDS = [{"hold_id": f"H{i}", "bbox_px": [x - 10, y - 10, x + 10, y + 10], "polygon_px": None}
         for i, (x, y) in enumerate([(100, 100), (300, 100), (100, 400), (300, 400), (300, 250)], 1)]


def data(n=120):
    limb_rows, com_rows = [], []
    for f in range(n):
        t = f * 1000 / 30
        second = f >= 70  # RH moves from H2 to H5 between frames 60 and 70
        pos = {"LH": (100, 100), "RH": (300, 250) if second else (300, 100), "LF": (100, 400), "RF": (300, 400)}
        if 60 <= f < 70:
            pos["RH"] = (300, 100 + 15 * (f - 59))
        for limb, (x, y) in pos.items():
            vis = 0.9
            if limb == "RH" and f % 6 and not 58 <= f < 72:  # seen 1 in 6 frames (and while moving)
                vis, x, y = 0.1, x + 80, y - 60
            limb_rows.append([f, t, limb, x, y, 0, 0, 0, vis])
        com_rows.append({"frame_idx": f, "timestamp_ms": t, "com_x_px": 200.0, "com_y_px": 250.0 - (10 if second else 0),
                         "reliability": 0.9})
    return pd.DataFrame(com_rows), pd.DataFrame(limb_rows, columns=LIMB_COLUMNS)


def test_stances_aggregate_sparse_hand_and_find_move():
    com, limbs = data()
    stances = build_stances(com, limbs, HOLDS, S)
    assert len(stances) == 2
    assert list(stances.RH_hold) == ["H2", "H5"]  # decided from the few well-seen frames
    assert list(stances.LH_hold) == ["H1", "H1"] and stances.n_unknown.eq(0).all()
    assert stances.RH_seen.iloc[0] < 0.3
    moves = build_moves(stances, com, S)
    assert moves.changed_limbs.tolist() == ["RH"] and moves.main_limb.tolist() == ["RH"]
    assert np.isclose(moves.com_dy_up.iloc[0], 10 / S)


def test_unknown_when_limb_never_seen():
    com, limbs = data()
    limbs.loc[limbs.limb == "LF", "visibility"] = 0.0
    stances = build_stances(com, limbs, HOLDS, S)
    assert (stances.LF_hold == "unknown").all()
    share = unknown_share(stances).set_index("limb")
    assert share.loc["LF", "stance_unknown"] == 1.0 and share.loc["LH", "stance_unknown"] == 0.0
