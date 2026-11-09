import numpy as np
import pandas as pd

from climbexp.contacts import DEFAULTS, body_occluded


def test_body_occluded_trunk_head_and_thigh():
    # stature 100 px: shoulders (0,0) (10,0), hips (10,20) (0,20), knees (0,45) (10,45), nose (5,-6)
    pts = {11: (0, 0), 12: (10, 0), 24: (10, 20), 23: (0, 20), 0: (5, -6), 25: (0, 45), 26: (10, 45)}
    wide = {c: pd.DataFrame({k: [v[i]] for k, v in pts.items()}) for i, c in enumerate(("x_px", "y_px"))}
    xs = np.array([[5.0, 40.0, 5.0, 14.0, 3.0, 25.0]])
    ys = np.array([[10.0, 10.0, -10.0, 10.0, 35.0, 35.0]])
    # inside trunk, far away, at the head, within the 5 px margin, on the left thigh, clear of both thighs
    assert body_occluded(xs, ys, wide, 100.0, DEFAULTS).tolist() == [[True, False, True, True, True, False]]
