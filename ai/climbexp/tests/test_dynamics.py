"""Dynamic move cues on synthetic CM tracks: free fall, despiking, static jitter."""
import numpy as np
import pandas as pd

from climbexp.dynamics import DEFAULTS, G, classify_move, com_track, free_fall, limb_speeds

FPS, STATURE = 30.0, 500.0


def com_frame(y_up_statures, rng, jitter=0.002):
    n = len(y_up_statures)
    return pd.DataFrame({"frame_idx": np.arange(n), "timestamp_ms": np.arange(n) * 1000 / FPS,
                         "com_x_px": 500 + rng.normal(0, jitter, n) * STATURE,
                         "com_y_px": -(np.asarray(y_up_statures) + rng.normal(0, jitter, n)) * STATURE, "reliability": 1.0})


def limbs_frame(n, moving):
    rows = []
    for limb in ("LH", "RH", "LF", "RF"):
        x = 400 + (np.arange(n) * 20.0 if moving else np.zeros(n))
        rows.append(pd.DataFrame({"frame_idx": np.arange(n), "timestamp_ms": np.arange(n) * 1000 / FPS, "limb": limb,
                                  "x_px": x, "y_px": 300.0, "visibility": 0.9}))
    return pd.concat(rows)


def run(y, moving):
    rng = np.random.default_rng(0)
    track = com_track(com_frame(y, rng), STATURE, DEFAULTS)
    return classify_move(track, limb_speeds(limbs_frame(len(y), moving), STATURE, DEFAULTS).groupby(level=0).first(), 10, len(y) - 10, FPS)


def test_free_fall_parabola_is_a_dyno():
    t = np.arange(60) / FPS
    y = np.where(t < 0.7, 2.0 * t - 0.5 * G * t ** 2, np.nan)  # launch up at 2 statures/s (~3.4 m/s), then fall
    y = pd.Series(y).ffill().to_numpy()
    r = run(y, moving=True)
    assert r["airborne"] and r["move_type"] == "dyno"


def test_still_climber_with_one_pose_spike_is_static():
    y = np.full(60, 1.0)
    y[30] += 0.5  # a one-frame pose glitch half a stature tall
    assert run(y, moving=False)["move_type"] == "static"


def test_free_fall_needs_no_limb_holding():
    t = np.arange(15) / FPS
    y = 1.0 + 1.5 * t - 0.5 * G * t ** 2  # rises, apex at 0.26 s, falls
    assert free_fall(t, y, np.zeros(15, int), DEFAULTS)
    assert not free_fall(t, y, np.full(15, 2), DEFAULTS)  # two limbs still on holds: not airborne
    t2 = np.arange(15) / FPS
    assert not free_fall(t2, 1.0 - 0.5 * G * t2 ** 2, np.zeros(15, int), DEFAULTS)  # slowing without an apex
