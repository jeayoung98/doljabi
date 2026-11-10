"""Past-motion features for every sample of samples.npz, from the per-frame tracks (native fps), past frames only.

The samples keep 3 poses 0.3 s apart, relative to the CM in the models, so the CM's own motion (weight shift) and
anything faster than 0.3 s is lost. Points are already in the wall frame (static camera, or registered into frame
0), so velocities are taken there, y up, statures/s, after a trailing median over MEDIAN_MS (causal; frame count set
from each video's fps, 24-60) against jitter:
  limb_vel  (n, 4, 3, 2): each limb end over the last WINDOWS_MS
  cm_vel    (n, 3, 2), cm_acc (n, 2): CM velocity over the same windows; last 0.3 s velocity minus the 0.3 s before
  anchor_vel (n, 2, 2), anchor_ok (n, 2): CM velocity relative to the limb ends that stayed on the same hold over
            the last 0.3 / 0.6 s (a held hold does not move, so this is the CM's motion with no camera
            registration error), averaged over those limbs; ok = at least one such limb
  limb_ok   (n, 4): the limb end was tracked at both ends of every window
Missing values are 0. Output _nextmove/motion.npz in samples.npz order (samples.npz is not rebuilt: encoders.npz
is aligned with it).
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from nextmove_dataset import load_tracks

WINDOWS_MS = (100, 300, 600)
MEDIAN_MS = 50  # ms; smoothing does not raise the in-flight / on-hold speed ratio (3.3 at 0, 2.8 at 150), 50 only drops one-frame spikes


def motion_at(times: np.ndarray, xy: np.ndarray, state: np.ndarray, held: np.ndarray, idx: np.ndarray,
              median_ms: float = MEDIAN_MS) -> dict:
    """Features at frame indices idx; times (T,), xy (T, 5, 2) statures image axes, state (T, 4), held (T, 4) ids.
    Positions first get a trailing median over the frames within median_ms before each frame (0: none)."""
    k = 1 + int(round(median_ms / np.median(np.diff(times)))) if len(times) > 1 else 1
    smooth = pd.DataFrame(xy.reshape(len(xy), -1)).rolling(k, min_periods=1).median().to_numpy().reshape(xy.shape)
    smooth = smooth * [1, -1]  # y up

    def back(w):  # frame index nearest t - w, never after t
        j = np.clip(np.searchsorted(times, times[idx] - w), 0, idx)
        return j, (times[idx] - times[j]) / 1000

    vel, ok = [], []
    for w in WINDOWS_MS:
        j, dt = back(w)
        d = smooth[idx] - smooth[j]
        vel.append(d / np.where(dt > 0, dt, np.nan)[:, None, None])
    vel = np.stack(vel, 1)  # (n, 3, 5, 2)
    ok = np.isfinite(vel[..., :4, :]).all((1, 3))
    j, dt = back(300)
    j2 = np.clip(np.searchsorted(times, times[j] - 300), 0, j)
    prev = (smooth[j, 4] - smooth[j2, 4]) / np.where(times[j] > times[j2], (times[j] - times[j2]) / 1000, np.nan)[:, None]
    out = dict(limb_vel=vel[:, :, :4].transpose(0, 2, 1, 3), cm_vel=vel[:, :, 4], cm_acc=vel[:, 1, 4] - prev,
               limb_ok=ok.astype(float))
    anchor, anchor_ok = [], []
    for w in (300, 600):
        j, dt = back(w)
        stay = (state[idx] == 1) & (state[j] == 1) & (held[idx] == held[j])  # (n, 4)
        rel = (smooth[idx, 4:5] - smooth[idx, :4]) - (smooth[j, 4:5] - smooth[j, :4])  # CM minus limb end, change
        rel = np.where(stay[..., None] & np.isfinite(rel), rel, np.nan) / np.where(dt > 0, dt, np.nan)[:, None, None]
        n = np.isfinite(rel[..., 0]).sum(1)
        anchor.append(np.where(n[:, None] > 0, np.nansum(rel, 1) / np.maximum(n, 1)[:, None], 0))
        anchor_ok.append(n > 0)
    out |= dict(anchor_vel=np.stack(anchor, 1), anchor_ok=np.stack(anchor_ok, 1).astype(float))
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--median-ms", type=float, default=MEDIAN_MS)
    ap.add_argument("--check", action="store_true", help="only print the noise check for this median, write nothing")
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    s = np.load(root / "_nextmove/samples.npz")
    video, frame = s["video"], s["frame"]
    stature = pd.read_csv(root / "_corpus/corpus_summary.csv").set_index("video_id").stature_px
    parts = {}
    for v in sorted(set(video)):
        k = load_tracks(root / v, stature[v])
        rows = np.where(video == v)[0]
        idx = np.searchsorted(k["frames"], frame[rows])
        assert (k["frames"][idx] == frame[rows]).all(), v
        for key, val in motion_at(k["times"], k["xy"], k["state"], k["held"].to_numpy(str), idx, a.median_ms).items():
            parts.setdefault(key, np.zeros((len(video), *val.shape[1:]), np.float32))[rows] = val
    if not a.check:
        np.savez_compressed(root / "_nextmove/motion.npz", **parts, windows_ms=np.array(WINDOWS_MS), median_ms=a.median_ms)
    print({k: v.shape for k, v in parts.items()})
    print("CM speed (statures/s) median by window:", np.median(np.linalg.norm(parts["cm_vel"], axis=-1), 0).round(3),
          "anchored ok:", parts["anchor_ok"].mean(0).round(2))
    # Noise floor: a limb on a hold should not move, so its speed is tracking error; compare with limbs in flight.
    speed = np.linalg.norm(parts["limb_vel"], axis=-1)  # (n, 4, windows)
    on, free = s["contact"] == 1, s["contact"] == 0
    for k, w in enumerate(WINDOWS_MS):
        a_, b_ = np.median(speed[..., k][on]), np.median(speed[..., k][free])
        print(f"median {a.median_ms:.0f} ms, window {w} ms limb speed: on hold {a_:.3f}, in flight {b_:.3f}, ratio {b_ / a_:.2f}")


if __name__ == "__main__":
    main()
