"""Single-image wall depth per video for the hold model's 3D columns (nextmove_holdmodel.py --depth3d).

Depth Pro (metric depth + focal) on one climber-free background per video: static cameras the per-pixel median of
N_BG frames spread over the clip, registered cameras the first frame (holds and points were moved into its pixels).
Depth Pro's absolute scale is unreliable (2.3-3.8x off on 6/7 10/26 groups, fail-diag c8), so only the ratio
r = depth / median depth is kept: a pixel (u, v) then lifts to ((u - cx), (v - cy), f) * r / stature_px, a 3D point
in stature units whose in-plane size matches the 2D features at the median depth. The focal is the model's own
(c8 --own-focal: 0.99-1.30x the VGGT focal).
Output _nextmove/depth.npz: video, f_px, cx, cy, stature_px, ds, and r_<i> (ratio map at 1/ds resolution) per video.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import cv2
import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.io_video import frames_at

MODEL, N_BG, DS = "apple/DepthPro-hf", 9, 8


def lift(px: np.ndarray, r: np.ndarray, f: float, cx: float, cy: float, stature: float, ds: int) -> np.ndarray:
    """(k, 2) pixel points -> (k, 3) points in statures (x right, y up, z away from the camera)."""
    i = np.clip((px[:, 1] // ds).astype(int), 0, r.shape[0] - 1)  # block i was sampled at i * ds + ds // 2
    j = np.clip((px[:, 0] // ds).astype(int), 0, r.shape[1] - 1)
    return np.c_[px[:, 0] - cx, cy - px[:, 1], np.full(len(px), f)] * r[i, j][:, None] / stature


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    a = ap.parse_args()
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    root = Path(load_config(a.config)["paths"]["output_dir"])
    videos = sorted(set(np.load(root / "_nextmove/samples.npz")["video"]))
    stature = pd.read_csv(root / "_corpus/corpus_summary.csv").set_index("video_id").stature_px
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    out = {"video": np.array(videos), "ds": DS}
    f_px, cxs, cys = [], [], []
    for k, v in enumerate(videos):
        meta = json.loads((root / v / "meta.json").read_text(encoding="utf-8"))
        t0 = float(pd.read_parquet(root / v / "skeleton.parquet", columns=["timestamp_ms"]).timestamp_ms.iloc[0])
        times = [t0] if meta["camera_motion"] == "registered" else list(np.linspace(0.05, 0.95, N_BG) * meta["duration_ms"])
        imgs = frames_at(meta["source_path"], times)
        bg = np.median(np.stack(imgs), 0).astype(np.uint8)
        assert bg.shape[:2] == (meta["height"], meta["width"]), (v, bg.shape)
        rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
        x = proc(images=rgb, return_tensors="pt").to("cuda", torch.float16)
        with torch.no_grad():
            p = proc.post_process_depth_estimation(model(**x), target_sizes=[rgb.shape[:2]])[0]
        d = p["predicted_depth"].float().cpu().numpy()
        out[f"r_{k}"] = (d / np.median(d))[DS // 2::DS, DS // 2::DS].astype(np.float16)
        f_px.append(float(p["focal_length"])); cxs.append(bg.shape[1] / 2); cys.append(bg.shape[0] / 2)
        print(f"{v}: {meta['camera_motion']}, {len(imgs)} frames, f {f_px[-1]:.0f} px", flush=True)
    out.update(f_px=np.array(f_px), cx=np.array(cxs), cy=np.array(cys), stature_px=stature.reindex(videos).to_numpy(float))
    np.savez_compressed(root / "_nextmove/depth.npz", **out)
    print(f"{len(videos)} videos")


if __name__ == "__main__":
    main()
