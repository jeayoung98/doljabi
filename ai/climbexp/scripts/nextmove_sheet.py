"""Contact sheets of the hold model's top-3 suggestions drawn on the real frame, hits and misses separately.

Takes out-of-fold predictions (holdmodel_ranks_<name>.csv from nextmove_holdmodel.py), keeps samples before the
release (the use case: a still state) from static-camera videos, one per video, and draws for each: every
detected hold (grey), the moving limb (white ring) and the other limb ends (dots), the hold it really went to
(green box) and suggestions 1-3 (red, orange, yellow numbers). Tiles are crops around the moving limb.
Static cameras only: registered videos keep coordinates in frame 0, not in the frame drawn.
Outputs data/processed/_nextmove/sheet_{hits,misses}.jpg.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import av
import cv2
import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.io_video import display_rotation, rotate_image
from climbexp.schema import LIMB_IDS

LIMBS = list(LIMB_IDS)
COLORS = [(0, 0, 255), (0, 140, 255), (0, 220, 255)]  # BGR: suggestion 1, 2, 3


def read_frame(path: str, t_ms: float) -> np.ndarray:
    """First decoded frame at or after t_ms, display-rotated (seek to the keyframe before, decode forward)."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        container.seek(int(max(0.0, t_ms - 1000) / 1000 / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.pts * frame.time_base * 1000 >= t_ms - 1:
                return rotate_image(frame.to_ndarray(format="bgr24"), display_rotation(frame, stream.metadata))
    raise ValueError(f"{path}: no frame at {t_ms} ms")


def tile(image: np.ndarray, holds: dict, points: np.ndarray, limb: int, true: str, top: list[str], caption: str,
         stature: float, size: int) -> np.ndarray:
    for h in holds.values():
        cv2.rectangle(image, *[tuple(map(int, c)) for c in np.reshape(h["bbox_px"], (2, 2))], (160, 160, 160), 2)
    if true in holds:
        cv2.rectangle(image, *[tuple(map(int, c)) for c in np.reshape(holds[true]["bbox_px"], (2, 2))], (0, 200, 0), 6)
    for k, h in reversed(list(enumerate(top))):
        c = tuple(map(int, holds[h]["center_px"]))
        cv2.circle(image, c, 22, COLORS[k], -1)
        cv2.putText(image, str(k + 1), (c[0] - 9, c[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    for j, p in enumerate(points[:4]):
        if np.isfinite(p).all():
            cv2.circle(image, tuple(map(int, p)), 26 if j == limb else 10, (255, 255, 255), 5 if j == limb else -1)
    half = int(0.6 * stature)  # crop 1.2 statures around the moving limb
    centre = points[limb] if np.isfinite(points[limb]).all() else np.array(image.shape[1::-1]) / 2
    cx, cy = np.clip(centre, 0, image.shape[1::-1]).astype(int)  # a limb guessed off-frame still gets a tile
    pad = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
    crop = cv2.resize(pad[cy:cy + 2 * half, cx:cx + 2 * half], (size, size))
    cv2.rectangle(crop, (0, 0), (size, 26), (0, 0, 0), -1)
    cv2.putText(crop, caption, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return crop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--model", default="mlp")
    parser.add_argument("--per-sheet", type=int, default=8)
    parser.add_argument("--size", type=int, default=420)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = Path(load_config(args.config)["paths"]["output_dir"])
    out = root / "_nextmove"
    d = dict(np.load(out / "samples.npz"))
    ranks = pd.read_csv(out / f"holdmodel_ranks_{args.model}.csv")
    stature = pd.read_csv(root / "_corpus/corpus_summary.csv").set_index("video_id").stature_px
    ranks["video"] = d["video"][ranks["sample"]]
    meta = {v: json.loads((root / v / "meta.json").read_text(encoding="utf-8")) for v in ranks.video.unique()}
    ranks = ranks[(ranks.dt_s >= 0) & ranks.video.map(lambda v: meta[v]["camera_motion"] == "static")]

    now = int(d["n_past"])
    for name, part in (("hits", ranks[ranks[args.model] <= 3]), ("misses", ranks[ranks[args.model] > 3])):
        picks = part.sample(frac=1, random_state=args.seed).drop_duplicates("video").head(args.per_sheet)
        tiles = []
        for r in picks.itertuples():
            i, v = r.sample, r.video
            holds = {h["hold_id"]: h for h in json.loads((root / v / "holds.json").read_text(encoding="utf-8"))}
            limb = int(d["move_limb"][i])
            image = read_frame(meta[v]["source_path"], float(d["t_ms"][i]))
            caption = f"{v[:18]} {LIMBS[limb]} rank {getattr(r, args.model)} release in {r.dt_s:.1f}s"
            tiles.append(tile(image, holds, d["pos"][i, now] * stature[v], limb, str(d["move_to"][i]),
                              [r.top1, r.top2, r.top3], caption, stature[v], args.size))
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        sheet = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        (out / f"sheet_{name}.jpg").write_bytes(cv2.imencode(".jpg", sheet)[1].tobytes())  # imwrite fails on non-ASCII paths
        print(f"{name}: {len(picks)} tiles from {len(part)} samples -> {out / f'sheet_{name}.jpg'}")


if __name__ == "__main__":
    main()
