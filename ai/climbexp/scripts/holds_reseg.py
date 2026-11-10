"""Redo the holds of the next-move corpus with a hold segmentation model, side by side with the current holds.

Same sample frames as the bundle (meta hold_sample_frames), same person filter, registration and multi-frame fusion
as the pipeline (holds.merge_detections), but each mask becomes the outline of its largest piece
(holdft_kit.mask_polygons; masks.xy bridges split masks into zigzags) and no MobileSAM pass: the model's mask is
the outline. Person boxes come from the bundle skeleton at the nearest saved frame, padded PAD x frame height.
Writes a parallel processed root (--out, e.g. data/processed_seg): per ok video of _corpus/corpus_summary.csv a
new holds.json, hard links to the other bundle files, and experiments/contacts recomputed on the new holds; plus
the corpus summary and a config pointing there, so the nextmove_* scripts run unchanged with --config <out config>.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd
import yaml

from climbexp.camera import homography_lookup
from climbexp.config import ROOT, load_config
from climbexp.contact_experiment import run_contact_experiment
from climbexp.geometry import box_area, intersection_area
from climbexp.holds import assign_ids, merge_detections
from climbexp.io_video import frames_at
from climbexp.pipeline import _registered
from holdeval_kit import climber_boxes
from holdft_kit import mask_polygons

PAD = 0.05


def polygon_area(points: list) -> float:
    return float(cv2.contourArea(np.asarray(points, np.float32)))
LINKED = ("meta.json", "skeleton.parquet", "limbs.parquet", "camera.parquet", "experiments/com/com.parquet")


def detect(model, image: np.ndarray, frame_idx: int, imgsz: int, conf: float, device: str) -> list[dict]:
    # Masks at the model's input size, then back to frame px: full-res masks of a 4K frame overflow a 6 GB GPU.
    s = min(1.0, imgsz / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else image
    r = model.predict(small, imgsz=imgsz, conf=conf, max_det=1000, retina_masks=True, half=True, device=device,
                      verbose=False)[0]
    if r.masks is None:
        return []
    out = []
    for p, box, c in zip(mask_polygons(r), r.boxes.xyxy.cpu().numpy() / s, r.boxes.conf.cpu().numpy()):
        if p is not None:
            p = p / s
            box = [*np.minimum(box[:2], p.min(0)).tolist(), *np.maximum(box[2:], p.max(0)).tolist()]
        out.append({"bbox_px": [float(v) for v in box], "polygon_px": None if p is None else p.tolist(),
                    "confidence": float(c), "frame_idx": frame_idx})
    return out


def video_holds(bundle: Path, model, config: dict, imgsz: int, conf: float, device: str) -> list[dict]:
    meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
    samples = sorted(meta["hold_sample_frames"])
    w, h = meta["width"], meta["height"]
    skeleton = pd.read_parquet(bundle / "skeleton.parquet")
    people = climber_boxes(skeleton, PAD * h)
    to_reference = (homography_lookup(pd.read_parquet(bundle / "camera.parquet"))
                    if meta.get("camera_motion") == "registered" else None)
    # Seek to the sample times instead of decoding the whole clip (frame times from the skeleton, interpolated).
    t = skeleton.groupby("frame_idx").timestamp_ms.first()
    images = frames_at(meta["source_path"], np.interp(samples, t.index, t.to_numpy()).tolist())
    dets = []
    for frame_idx, image in zip(samples, images):
        found = detect(model, image, frame_idx, imgsz, conf, device)
        if to_reference is not None:  # into frame 0 px, where the skeleton already is
            found = [d for d in (_registered(d, to_reference(frame_idx), w, h) for d in found) if d]
        if len(people):
            row = people.iloc[np.abs(people.index.to_numpy() - frame_idx).argmin()]
            person = row[["x0", "y0", "x1", "y1"]].tolist()
            found = [d for d in found if intersection_area(d["bbox_px"], person) / box_area(d["bbox_px"])
                     <= config["person_overlap_fraction"]]
        dets += found
    return merge_detections(dets, len(samples), config)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="parallel processed root, e.g. data/processed_seg")
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, help="first n videos only (trial)")
    ap.add_argument("--part", default="0/1", help="k/n: this worker takes every n-th video from k (parallel runs)")
    ap.add_argument("--max-area", type=float,
                    help="drop holds whose outline covers more than this fraction of the frame (volumes, wall false positives)")
    a = ap.parse_args()
    config = load_config(a.config)
    root, out = Path(config["paths"]["output_dir"]), a.out.resolve()
    summary = pd.read_csv(root / "_corpus/corpus_summary.csv", encoding="utf-8-sig")
    k, n = map(int, a.part.split("/"))
    videos = [v for v in summary.query("status == 'ok'").video_id if not v.startswith("test")][:a.limit][k::n]
    (out / "_corpus").mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "_corpus/corpus_summary.csv", index=False)
    raw = yaml.safe_load((a.config).read_text(encoding="utf-8"))
    raw["paths"]["output_dir"] = str(out)
    out_config = out / "config.yaml"
    out_config.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    for video in videos:
        target = out / video
        if (target / "experiments/contacts/moves.csv").exists():
            continue  # resume
        holds = video_holds(root / video, model, config["holds"], a.imgsz, a.conf, a.device)
        if a.max_area:
            meta = json.loads((root / video / "meta.json").read_text(encoding="utf-8"))
            limit = a.max_area * meta["width"] * meta["height"]
            holds = assign_ids([h for h in holds if not h["polygon_px"] or polygon_area(h["polygon_px"]) <= limit])
        for name in LINKED:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            if not (target / name).exists():
                os.link(root / video / name, target / name)
        (target / "holds.json").write_text(json.dumps(holds), encoding="utf-8")
        s = run_contact_experiment(target, plot=False)
        old = len(json.loads((root / video / "holds.json").read_text(encoding="utf-8")))
        print(f"{video}: holds {old} -> {len(holds)}, moves {s.get('n_moves')}", flush=True)
    print(f"done; run nextmove_* with --config {out_config}")


if __name__ == "__main__":
    main()
