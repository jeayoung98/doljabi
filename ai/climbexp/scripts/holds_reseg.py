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


def people_mask(model, image: np.ndarray, device: str, conf: float = 0.3) -> np.ndarray:
    """Every person in the frame (COCO segmentation model, class 0), dilated by 1% of the frame height. The skeleton
    box covers the climber only; people sitting or belaying in view were detected as holds (11/12)."""
    r = model.predict(image, classes=[0], conf=conf, retina_masks=True, half=True, device=device, verbose=False)[0]
    if r.masks is None:
        return np.zeros(image.shape[:2], bool)
    m = r.masks.data.cpu().numpy().any(0).astype(np.uint8)
    if m.shape != image.shape[:2]:
        m = cv2.resize(m, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    k = max(3, int(0.01 * image.shape[0]) | 1)
    return cv2.dilate(m, np.ones((k, k), np.uint8)).astype(bool)


def outside_people(dets: list[dict], mask: np.ndarray, frac: float) -> list[dict]:
    """Detections with at most frac of their outline (box when none) on a person."""
    h, w = mask.shape
    out = []
    for d in dets:
        x0, y0, x1, y1 = d["bbox_px"]
        p = np.asarray(d["polygon_px"] or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        bx0, by0 = np.clip(np.floor(p.min(0)).astype(int), 0, [w - 1, h - 1])
        bx1, by1 = np.clip(np.ceil(p.max(0)).astype(int), 0, [w - 1, h - 1])
        m = np.zeros((by1 - by0 + 1, bx1 - bx0 + 1), np.uint8)
        cv2.fillPoly(m, [np.round(p - (bx0, by0)).astype(np.int32)], 1)
        n = m.sum()
        if not n or (mask[by0:by1 + 1, bx0:bx1 + 1] & m.astype(bool)).sum() <= frac * n:
            out.append(d)
    return out


def video_holds(bundle: Path, model, config: dict, imgsz: int, conf: float, device: str,
                person_model=None, people_overlap: float = 0.3) -> list[dict]:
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
        if person_model is not None:  # in the frame's own px, before registration
            found = outside_people(found, people_mask(person_model, image, device), people_overlap)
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
    ap.add_argument("--params", default="{}", help='contact parameters as JSON, e.g. {"occlusion": true} for an _occ root')
    ap.add_argument("--max-area", type=float,
                    help="drop holds whose outline covers more than this fraction of the frame (volumes, wall false positives)")
    ap.add_argument("--volume-area", type=float, help="keep holds over this fraction of the frame as type 'volume' "
                    "(11/12, instead of --max-area dropping them; contacts prefer the smaller outline inside both)")
    ap.add_argument("--people-weights", type=Path, help="COCO segmentation weights: drop detections on any person in "
                    "the frame, not only the skeleton's climber (e.g. models/yolo11x-seg.pt)")
    ap.add_argument("--people-overlap", type=float, default=0.3, help="fraction of a detection on a person that drops it")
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
    people = YOLO(str(a.people_weights)) if a.people_weights else None
    for video in videos:
        target = out / video
        if (target / "experiments/contacts/moves.csv").exists():
            continue  # resume
        holds = video_holds(root / video, model, config["holds"], a.imgsz, a.conf, a.device, people, a.people_overlap)
        meta = json.loads((root / video / "meta.json").read_text(encoding="utf-8"))
        frame = meta["width"] * meta["height"]
        if a.max_area:
            holds = assign_ids([h for h in holds if not h["polygon_px"] or polygon_area(h["polygon_px"]) <= a.max_area * frame])
        if a.volume_area:
            for h in holds:
                if h["polygon_px"] and polygon_area(h["polygon_px"]) > a.volume_area * frame:
                    h["type"] = "volume"
        for name in LINKED:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            if not (target / name).exists():
                os.link(root / video / name, target / name)
        (target / "holds.json").write_text(json.dumps(holds), encoding="utf-8")
        s = run_contact_experiment(target, params=json.loads(a.params), plot=False)
        old = len(json.loads((root / video / "holds.json").read_text(encoding="utf-8")))
        print(f"{video}: holds {old} -> {len(holds)}, moves {s.get('n_moves')}", flush=True)
    print(f"done; run nextmove_* with --config {out_config}")


if __name__ == "__main__":
    main()
