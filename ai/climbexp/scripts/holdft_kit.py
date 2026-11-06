"""Fine-tuning labelling kit: frames from walls not in the hold eval set, pre-labelled by the hold seg model.

Bundles come from a processed folder (default: the team's doljabi extraction). A video is skipped when its wall may
be in the eval frames (data/processed/_holdeval/manifest.csv groups): same recording date, the numbered-route set
(NNN_XXn names) or the eval IMG_0xxx batch. Static cameras only; videos are taken one per date in turn (undated
IMG_ videos share one key), one frame each: the frame where the climber covers the fewest holds (holdeval_kit).
Pre-labels are the model's masks as LabelMe polygons (label "hold", simplified by EPS_PX), saved next to each image
so X-AnyLabeling opens them for correction. Training labels only: pre-labelled eval frames would inflate recall.
Writes <out>/<video>.jpg, <out>/<video>.json, <out>/manifest.csv.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.io_video import frames_at
from holdeval_kit import climber_boxes, pick_frame

EPS_PX, PAD = 1.5, 0.05  # PAD: climber box padding, fraction of frame height


def recording_date(video: str) -> str | None:
    m = re.search(r"(20\d{2})[_-]?(\d{2})[_-]?(\d{2})", video)
    return "".join(m.groups()) if m else None


def overlaps_eval(video: str, eval_groups: set[str]) -> bool:
    if recording_date(video) in eval_groups:
        return True
    if re.search(r"(?:^|_)\d{3}_[SF][DJ]\d", video):  # also "Copy_of_054_FJ0_..."
        return any(g.startswith("route") for g in eval_groups)
    return "IMG" in eval_groups and bool(re.match(r"IMG_0\d{3}_", video))


def mask_polygons(r) -> list[np.ndarray | None]:
    """Per instance (aligned with r.boxes), the outline (px) of the mask's largest connected piece, None if under 3
    points. ultralytics masks.xy instead bridges all pieces of a split mask into one zigzag polygon."""
    if r.masks is None:
        return []
    masks = r.masks.data.cpu().numpy().astype(np.uint8)
    scale = np.array([r.orig_shape[1] / masks.shape[2], r.orig_shape[0] / masks.shape[1]])
    out = []
    for m in masks:
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p = max(cs, key=cv2.contourArea).reshape(-1, 2) * scale if cs else None
        out.append(p if p is not None and len(p) >= 3 else None)
    return out


def labelme(polys: list[np.ndarray], name: str, w: int, h: int) -> dict:
    shapes = [{"label": "hold", "points": p.tolist(), "group_id": None, "description": "", "shape_type": "polygon",
               "flags": {}} for p in polys]
    return {"version": "5.0.1", "flags": {}, "shapes": shapes, "imagePath": name, "imageData": None,
            "imageHeight": h, "imageWidth": w}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, required=True, help="folder of pipeline bundles")
    ap.add_argument("--eval-manifest", type=Path, required=True, help="_holdeval/manifest.csv")
    ap.add_argument("--weights", type=Path, required=True, help="hold seg model (best.pt)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    eval_groups = set(pd.read_csv(a.eval_manifest).group.astype(str))
    by_key = defaultdict(list)
    for meta_path in sorted(a.processed.glob("*/meta.json")):
        video, meta = meta_path.parent.name, json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("camera_motion") == "static" and not overlaps_eval(video, eval_groups):
            by_key[recording_date(video) or "undated"].append(video)
    rng = np.random.default_rng(0)
    queues = {k: list(rng.permutation(v)) for k, v in sorted(by_key.items())}
    picks = []
    while len(picks) < a.n and any(queues.values()):
        for q in queues.values():
            if q and len(picks) < a.n:
                picks.append(q.pop())
    print(f"{sum(map(len, by_key.values()))} candidate videos on {len(by_key)} dates, taking {len(picks)}", flush=True)
    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for video in picks:
        bundle = a.processed / video
        meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
        holds = json.loads((bundle / "holds.json").read_text(encoding="utf-8"))
        centres = np.array([h["center_px"] for h in holds]).reshape(-1, 2)
        boxes = climber_boxes(pd.read_parquet(bundle / "skeleton.parquet"), PAD * meta.get("height", 1080))
        frame, _ = pick_frame(boxes, centres) if len(boxes) else (0, 0)
        t_ms = float(boxes.loc[frame, "t_ms"]) if len(boxes) else 0.0
        img = frames_at(meta["source_path"], [t_ms])[0]
        r = model.predict(img, imgsz=a.imgsz, conf=0.25, max_det=1000, retina_masks=True, device=a.device, verbose=False)[0]
        polys = [cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), EPS_PX, True).reshape(-1, 2)
                 for p in mask_polygons(r) if p is not None]
        polys = [p.round(1) for p in polys if len(p) >= 3]
        cv2.imwrite(str(a.out / f"{video}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (a.out / f"{video}.json").write_text(json.dumps(labelme(polys, f"{video}.jpg", img.shape[1], img.shape[0])),
                                             encoding="utf-8")
        rows.append(dict(video=video, date=recording_date(video), source=Path(meta["source_path"]).name, frame_idx=frame,
                         t_ms=round(t_ms), width=img.shape[1], height=img.shape[0], prelabels=len(polys)))
        print(video, frame, len(polys), flush=True)
    pd.DataFrame(rows).to_csv(a.out / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
