"""Labelling kit for measuring the hold detector: one frame per split group, the climber covering the fewest holds.

Per group (route / date / IMG, the next-move folds) one video is drawn (static camera first, seed 0). In it, frames
every SCAN_MS are scored by how many detected hold centres fall inside the climber's box (all landmarks, padded);
frames where the pose found nobody are skipped (the climber is usually still there, undetected). The lowest score
wins, earliest on ties. Writes data/processed/_holdeval/:
  frames/<video>.jpg   the clean frame as displayed (rotation applied)
  label/<video>.jpg    the same frame with only the climber box (red): label on this, from scratch
  overlay/<video>.jpg  current detections (yellow, hold id) and the climber box (red, ignored when scoring)
  pred/<video>.csv     current detections in that frame's pixels (registered cameras: warped back from frame 0)
  manifest.csv         video, group, camera, frame_idx, t_ms, size, climber box, holds counted inside it
Labels from scratch, not by correcting the predictions: corrected predictions lean towards what the model found.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.camera import applied_homographies, homography_lookup
from climbexp.config import ROOT, load_config
from climbexp.io_video import frames_at

SCAN_MS, PAD = 500, 0.05  # PAD: climber box padding, fraction of stature


def climber_boxes(skeleton: pd.DataFrame, pad_px: float) -> pd.DataFrame:
    """Per frame: x0 y0 x1 y1 of all finite landmarks (reference px), padded; frames without a pose are absent."""
    sk = skeleton.dropna(subset=["x_px", "y_px"])
    b = sk.groupby("frame_idx").agg(x0=("x_px", "min"), y0=("y_px", "min"), x1=("x_px", "max"), y1=("y_px", "max"),
                                    t_ms=("timestamp_ms", "first"))
    b[["x0", "y0"]] -= pad_px
    b[["x1", "y1"]] += pad_px
    return b


def pick_frame(boxes: pd.DataFrame, centres: np.ndarray, scan_ms: float = SCAN_MS) -> tuple[int, int]:
    """(frame_idx, holds inside the climber box) of the least-covering frame among frames every scan_ms."""
    t = boxes.t_ms.to_numpy()
    take = np.unique(np.searchsorted(t, np.arange(t[0], t[-1] + 1, scan_ms)).clip(0, len(t) - 1))
    b = boxes.iloc[take]
    inside = ((centres[None, :, 0] >= b.x0.to_numpy()[:, None]) & (centres[None, :, 0] <= b.x1.to_numpy()[:, None]) &
              (centres[None, :, 1] >= b.y0.to_numpy()[:, None]) & (centres[None, :, 1] <= b.y1.to_numpy()[:, None])).sum(1)
    i = int(np.argmin(inside))
    return int(b.index[i]), int(inside[i])


def warp(points: np.ndarray, h: np.ndarray) -> np.ndarray:
    p = np.c_[points, np.ones(len(points))] @ h.T
    return p[:, :2] / p[:, 2:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    out = root / "_holdeval"
    for sub in ("frames", "label", "overlay", "pred"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    s = np.load(root / "_nextmove/samples.npz")
    group_of = dict(zip(s["video"], s["group"]))
    stature = pd.read_csv(root / "_corpus/corpus_summary.csv").set_index("video_id").stature_px
    rng = np.random.default_rng(0)
    rows = []
    for group in sorted(set(group_of.values())):
        vids = sorted(v for v, g in group_of.items() if g == group)
        meta = {v: json.loads((root / v / "meta.json").read_text(encoding="utf-8")) for v in vids}
        static = [v for v in vids if meta[v]["camera_motion"] == "static"]
        video = rng.choice(static or vids)
        m, bundle = meta[video], root / video
        holds = json.loads((bundle / "holds.json").read_text(encoding="utf-8"))
        centres = np.array([h["center_px"] for h in holds])
        boxes = climber_boxes(pd.read_parquet(bundle / "skeleton.parquet"), PAD * stature[video])
        frame, covered = pick_frame(boxes, centres)
        t_ms = float(boxes.loc[frame, "t_ms"])
        img = frames_at(m["source_path"], [t_ms])[0]
        # Reference (frame 0) px -> this frame's px; identity for static cameras.
        to_frame = np.linalg.inv(homography_lookup(applied_homographies(pd.read_parquet(bundle / "camera.parquet"),
                                                                        m["camera_motion"]))(frame))
        pred = []
        for h in holds:
            x0, y0, x1, y1 = h["bbox_px"]
            c = warp(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), to_frame)
            pred.append([h["hold_id"], *c.min(0), *c.max(0), h["confidence"]])
        pred = pd.DataFrame(pred, columns=["hold_id", "x0", "y0", "x1", "y1", "confidence"])
        pred.to_csv(out / "pred" / f"{video}.csv", index=False)
        cb = warp(boxes.loc[frame, ["x0", "y0", "x1", "y1"]].to_numpy(float).reshape(2, 2), to_frame).ravel()
        over = img.copy()
        thick = max(1, img.shape[1] // 1000)
        for p in pred.itertuples():
            cv2.rectangle(over, (int(p.x0), int(p.y0)), (int(p.x1), int(p.y1)), (0, 220, 255), thick)
            cv2.putText(over, p.hold_id, (int(p.x0), int(p.y0) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thick, (0, 220, 255), thick)
        lab = img.copy()
        for im in (over, lab):
            cv2.rectangle(im, (int(cb[0]), int(cb[1])), (int(cb[2]), int(cb[3])), (0, 0, 255), 2 * thick)
        for sub, im in (("frames", img), ("label", lab), ("overlay", over)):
            (out / sub / f"{video}.jpg").write_bytes(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        rows.append(dict(video=video, group=group, camera=m["camera_motion"], source=Path(m["source_path"]).name,
                         frame_idx=frame, t_ms=round(t_ms), width=img.shape[1], height=img.shape[0],
                         climber_x0=cb[0], climber_y0=cb[1], climber_x1=cb[2], climber_y1=cb[3],
                         n_pred=len(pred), pred_inside_climber=covered))
        print(f"{group}: {video} frame {frame} ({m['camera_motion']}), {len(pred)} holds, {covered} under the climber", flush=True)
    pd.DataFrame(rows).round(1).to_csv(out / "manifest.csv", index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
