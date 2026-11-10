"""Whole-body features for every sample of samples.npz, from skeleton.parquet (MediaPipe 33 landmarks), past only.

At the limb ends a still pose gives no hint of the next limb (their speed is at the noise floor), so this looks at
the rest of the body: where the head points (climbers look at the next hold), shoulder and hip lines, trunk lean,
elbow and knee bend and how far each limb reaches, plus their change over the last 0.3 s. Wall frame (static or
registered px), y up, statures, after the trailing median of nextmove_motion.py. Face visibility is not used:
MediaPipe reports ~1.0 for the face even with the back to the camera.
  head_pos (n, 2): ear midpoint at t, image axes (for the gaze cosine to each hold in nextmove_factor.py)
  head_dir (n, 2): unit 2D vector ear midpoint -> nose, y up
  per_limb (n, 4, 3): cos of the elbow/knee angle, limb reach (wrist-shoulder / ankle-hip), its 0.3 s change
  shared   (n, 18): head_dir, head length, 3D head direction (MediaPipe world, y up), shoulder line R-L, hip line,
           trunk (shoulder mid - hip mid), 0.3 s change of head_dir, shoulder line and trunk
Output _nextmove/body.npz in samples.npz order.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from nextmove_motion import MEDIAN_MS

NOSE, EARS = 0, (7, 8)
SHOULDERS, HIPS = (11, 12), (23, 24)
CHAINS = [(11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28)]  # LH RH LF RF: root, middle joint, end


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 0, v / np.where(n > 0, n, 1), 0)


def pose_parts(p: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, ...]:
    """p: (n, 33, 2) statures y up, w: (n, 33, 3) world y up -> head_dir, head_len, head3, shoulder, hip, trunk,
    per-limb cos angle (n, 4), reach (n, 4)."""
    ear = p[:, EARS].mean(1)
    head = p[:, NOSE] - ear
    head3 = unit(w[:, NOSE] - w[:, EARS].mean(1))
    shoulder, hip = p[:, SHOULDERS[1]] - p[:, SHOULDERS[0]], p[:, HIPS[1]] - p[:, HIPS[0]]
    trunk = p[:, SHOULDERS].mean(1) - p[:, HIPS].mean(1)
    cos, reach = [], []
    for root, mid, end in CHAINS:
        a, b = unit(p[:, root] - p[:, mid]), unit(p[:, end] - p[:, mid])
        cos.append((a * b).sum(-1)); reach.append(np.linalg.norm(p[:, end] - p[:, root], axis=-1))
    return unit(head), np.linalg.norm(head, axis=-1), head3, shoulder, hip, trunk, np.stack(cos, 1), np.stack(reach, 1)


def body_at(times: np.ndarray, xy: np.ndarray, world: np.ndarray, idx: np.ndarray, median_ms: float = MEDIAN_MS) -> dict:
    """xy (T, 33, 2) statures image axes, world (T, 33, 3) MediaPipe world (y down); features at frame indices idx."""
    k = 1 + int(round(median_ms / np.median(np.diff(times)))) if len(times) > 1 else 1
    sm = lambda a: pd.DataFrame(a.reshape(len(a), -1)).rolling(k, min_periods=1).median().to_numpy().reshape(a.shape)
    p, w = sm(xy) * [1, -1], sm(world) * [1, -1, 1]
    j = np.clip(np.searchsorted(times, times[idx] - 300), 0, idx)
    now, past = pose_parts(p[idx], w[idx]), pose_parts(p[j], w[j])
    head_dir, head_len, head3, shoulder, hip, trunk, cos, reach = now
    shared = np.c_[head_dir, head_len, head3, shoulder, hip, trunk,
                   head_dir - past[0], shoulder - past[3], trunk - past[5]]
    out = dict(head_pos=xy[idx][:, EARS].mean(1), head_dir=head_dir, shared=shared,
               per_limb=np.stack([cos, reach, reach - past[7]], -1))
    return {key: np.nan_to_num(v).astype(np.float32) for key, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    s = np.load(root / "_nextmove/samples.npz")
    video, frame = s["video"], s["frame"]
    stature = pd.read_csv(root / "_corpus/corpus_summary.csv").set_index("video_id").stature_px
    parts = {}
    for v in sorted(set(video)):
        sk = pd.read_parquet(root / v / "skeleton.parquet", columns=["frame_idx", "timestamp_ms", "landmark_id",
                                                                      "x_px", "y_px", "wx", "wy", "wz"])
        wide = sk.pivot(index="frame_idx", columns="landmark_id")
        frames = wide.index.to_numpy()
        times = sk.drop_duplicates("frame_idx").set_index("frame_idx").timestamp_ms.reindex(frames).to_numpy()
        xy = np.stack([wide["x_px"].to_numpy(), wide["y_px"].to_numpy()], -1) / stature[v]
        world = np.stack([wide[c].to_numpy() for c in ("wx", "wy", "wz")], -1)
        rows = np.where(video == v)[0]
        idx = np.searchsorted(frames, frame[rows])
        assert (frames[idx] == frame[rows]).all(), v
        for key, val in body_at(times, xy, world, idx).items():
            parts.setdefault(key, np.zeros((len(video), *val.shape[1:]), np.float32))[rows] = val
    np.savez_compressed(root / "_nextmove/body.npz", **parts)
    print({k: v.shape for k, v in parts.items()})


if __name__ == "__main__":
    main()
