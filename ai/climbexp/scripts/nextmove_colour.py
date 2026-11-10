"""Mean CIE Lab colour of every hold, for the hold model's route-colour features (nextmove_holdmodel.py --colour).

Static cameras: from the frame SAM took the hold's mask from (the climber does not hide it), as nextmove_encoders.py
does, and holds already in its encoders.npz are copied instead of decoded again. Registered cameras: from frame 0,
whose pixels the holds were moved into (the mask frame's own pixels do not line up with the stored outline).
Output _nextmove/hold_lab.json: video -> hold id -> [L, a, b] (OpenCV 8-bit Lab); holds with an empty mask left out.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.io_video import frames_at


def hold_lab(bundle: Path, path: str, frame0: bool) -> dict:
    """hold id -> mean Lab inside its polygon (box if no SAM outline)."""
    holds = json.loads((bundle / "holds.json").read_text(encoding="utf-8"))
    sk = pd.read_parquet(bundle / "skeleton.parquet", columns=["frame_idx", "timestamp_ms"]).drop_duplicates("frame_idx")
    t_of = dict(zip(sk.frame_idx, sk.timestamp_ms))
    idx = [] if frame0 else sorted({h["mask_frame_idx"] for h in holds if h.get("mask_frame_idx") is not None})
    imgs = dict(zip(idx, frames_at(path, [t_of[i] for i in idx])))
    first = frames_at(path, [float(sk.timestamp_ms.iloc[0])])[0]
    out = {}
    for h in holds:
        img = imgs.get(h.get("mask_frame_idx"), first)
        x0, y0, x1, y1 = h["bbox_px"]
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(h["polygon_px"] or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).astype(np.int32)], 1)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[mask > 0]
        if len(lab):
            out[h["hold_id"]] = lab.mean(0).round(2).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    videos = sorted(set(np.load(root / "_nextmove/samples.npz")["video"]))
    out = {}
    enc = root / "_nextmove/encoders.npz"
    if enc.exists():
        e = np.load(enc)
        for v, h, lab in zip(e["hold_video"], e["hold_id"], e["lab"]):
            if np.isfinite(lab).all():
                out.setdefault(str(v), {})[str(h)] = np.round(lab.astype(float), 2).tolist()
    for v in videos:
        meta = json.loads((root / v / "meta.json").read_text(encoding="utf-8"))
        if v not in out:
            out[v] = hold_lab(root / v, meta["source_path"], meta["camera_motion"] == "registered")
            print(f"{v}: {len(out[v])} holds ({meta['camera_motion']})", flush=True)
    out = {v: out[v] for v in videos}
    (root / "_nextmove/hold_lab.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(out)} videos, {sum(map(len, out.values()))} holds")


if __name__ == "__main__":
    main()
