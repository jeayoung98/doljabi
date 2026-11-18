"""Swap the skeleton of processed bundles for RTMW (COCO-WholeBody 133 points) and redo everything downstream.

Same videos, frames, camera registration and holds; only the 2D pose differs, so next-move results compare the pose
models. RTMW sources (npz from other runs on the server), first match wins:
  --rtmw-a  ~/pose_cmp/seg_rtmw/out/<label video_id>.npz  (frame, kps (N,133,2), scores raw SimCC ~2-7, width, height)
  --rtmw-b  doljabi/pose_rtmw_v1/<file stem>.npz           (frame, kps, scores ~0-1, width, height)
The 133 points go into the 33 MediaPipe landmarks (MAP; mouth corners and inner/outer eyes reuse the nose and eyes).
Visibility = score / A_SCALE for source A, the score itself for B (assumption: no shared calibration exists; both
put the median body joint near 0.8-0.9). z and world coordinates are 0 (only image px are used downstream).
Registered cameras: the bundle's homographies move the frame px into reference px, as in the pipeline.
Writes <out>/<video_id>/ with the new skeleton/limbs, hard links to meta/holds/camera, the CM and contact
experiments, a config pointing there, and <out>/_swap.csv (which source per video). Videos without RTMW are left out.
Then run stance_corpus.py and the nextmove_* scripts with --config <out>/config.yaml.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import yaml

from climbexp.camera import register_skeleton
from climbexp.com_experiment import run_com_experiment
from climbexp.config import ROOT, load_config
from climbexp.contact_experiment import run_contact_experiment
from climbexp.pose import derive_limbs
from climbexp.schema import LANDMARK_NAMES, SKELETON_COLUMNS

# MediaPipe landmark id -> COCO-WholeBody index (body 0-16, feet 17-22, left hand 91-111, right hand 112-132).
MAP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 4, 9: 0, 10: 0, 11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10,
       17: 108, 18: 129, 19: 96, 20: 117, 21: 94, 22: 115, 23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16,
       29: 19, 30: 22, 31: 17, 32: 20}
A_SCALE = 5.0
LINKED = ("meta.json", "holds.json", "camera.parquet")


def rtmw_skeleton(npz: dict, scale: float, times: pd.Series, w: int, h: int) -> pd.DataFrame:
    """33-landmark skeleton rows (frames the source has and the bundle knows)."""
    frames = np.asarray(npz["frame"], int)
    keep = np.isin(frames, times.index)
    frames, kps, sc = frames[keep], np.asarray(npz["kps"], float)[keep], np.asarray(npz["scores"], float)[keep]
    sx, sy = w / float(npz["width"]), h / float(npz["height"])
    idx = np.array([MAP[i] for i in range(33)])
    x, y = kps[:, idx, 0] * sx, kps[:, idx, 1] * sy
    vis = np.clip(sc[:, idx] / scale, 0, 1)
    detected = np.isfinite(x).all(1) & (sc[:, :17].max(1) > 0)
    n = len(frames)
    t = pd.DataFrame({"frame_idx": np.repeat(frames, 33), "timestamp_ms": np.repeat(times.loc[frames].to_numpy(), 33),
                      "landmark_id": np.tile(np.arange(33), n), "landmark_name": np.tile(LANDMARK_NAMES, n),
                      "x_px": x.ravel(), "y_px": y.ravel(), "x_norm": x.ravel() / w, "y_norm": y.ravel() / h,
                      "z": 0.0, "visibility": vis.ravel(), "presence": vis.ravel(), "wx": 0.0, "wy": 0.0, "wz": 0.0,
                      "detected": np.repeat(detected, 33)})
    t.loc[~t.detected, SKELETON_COLUMNS[4:14]] = np.nan
    return t[SKELETON_COLUMNS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml", help="source (MediaPipe) bundles")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True, help="label CSV with file_name and video_id (source A names)")
    ap.add_argument("--rtmw-a", type=Path, required=True)
    ap.add_argument("--rtmw-b", type=Path, required=True)
    ap.add_argument("--part", default="0/1", help="k/n: this worker takes every n-th bundle from k (parallel runs)")
    a = ap.parse_args()
    k, n = map(int, a.part.split("/"))
    root, out = Path(load_config(a.config)["paths"]["output_dir"]), a.out.resolve()
    norm = lambda s: unicodedata.normalize("NFC", str(s))
    labels = pd.read_csv(a.split, encoding="utf-8-sig")
    vid_of = {norm(f): v for f, v in zip(labels.file_name, labels.video_id)}
    out.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    raw["paths"]["output_dir"] = str(out)
    (out / "config.yaml").write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    rows = []
    for meta_path in sorted(root.glob("*/meta.json"))[k::n]:
        bundle = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        src = norm(Path(meta["source_path"]).name)
        cands = [(a.rtmw_a / f"{vid_of.get(src, '-')}.npz", "A", A_SCALE), (a.rtmw_b / f"{Path(src).stem}.npz", "B", 1.0)]
        hit = next(((p, s, k) for p, s, k in cands if p.exists()), None)
        row = {"video_id": bundle.name, "source": None}
        if hit is None:
            rows.append(row); continue
        target = out / bundle.name
        if (target / "experiments/contacts/moves.csv").exists():
            rows.append({**row, "source": hit[1], "status": "done before"}); continue
        try:
            z = np.load(hit[0])  # numeric arrays only; no pickled objects are read
            npz = {k: z[k] for k in ("frame", "kps", "scores", "width", "height")}
            w, h = meta["width"], meta["height"]
            if (float(npz["width"]) > float(npz["height"])) != (w > h):
                rows.append({**row, "source": hit[1], "status": "orientation differs"}); continue
            times = pd.read_parquet(bundle / "skeleton.parquet", columns=["frame_idx", "timestamp_ms"]).groupby("frame_idx").timestamp_ms.first()
            sk = rtmw_skeleton(npz, hit[2], times, w, h)
            if meta.get("camera_motion") == "registered":
                sk = register_skeleton(sk, pd.read_parquet(bundle / "camera.parquet"), w, h)
            target.mkdir(exist_ok=True)
            for name in LINKED:
                if not (target / name).exists():
                    os.link(bundle / name, target / name)
            sk.to_parquet(target / "skeleton.parquet", index=False)
            derive_limbs(sk).to_parquet(target / "limbs.parquet", index=False)
            com = run_com_experiment(target)
            con = run_contact_experiment(target, plot=False)
            rows.append({**row, "source": hit[1], "status": con.get("status"), "frames": int(sk.frame_idx.nunique()),
                         "bundle_frames": len(times), "com": com.get("status")})
            print(bundle.name, hit[1], rows[-1]["frames"], "/", len(times), con.get("status"), flush=True)
        except Exception as error:  # report and continue
            rows.append({**row, "source": hit[1], "status": f"error: {type(error).__name__}: {error}"})
            print(bundle.name, "error", error, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / f"_swap_{k}of{n}.csv", index=False)
    print(t.source.value_counts(dropna=False).to_string(), "\n", t.status.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
