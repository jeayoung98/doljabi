"""Train a YOLO segmentation hold model on ClimbInst (HF ClimbVision/ClimbInst; CC BY-NC-SA 4.0, non-commercial).

ClimbInst: 1,169 / 290 / 50 train / validation / test images, LabelMe polygons, holds and volumes as one class.
The polygons become YOLO-seg txt next to the images (<split>/labels/); the split lists only keep images with an
annotation whose size matches the image as loaded (a missing label file would teach "no holds here").
The result loads in holds.py unchanged (single class, masks -> polygon_px), replacing YOLO boxes + MobileSAM.
--data trains on a ready YOLO-seg yaml instead (e.g. orackgarock_v2, 6 hold types; the team recipe there is
--hsv-h 0 --degrees 5 --imgsz 1024: hue carries the route colour).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SPLITS = ("train", "validation", "test")


def labelme_to_yolo(ann: dict) -> list[str]:
    """LabelMe polygons -> YOLO-seg lines (class 0, xy normalised to the image)."""
    wh = np.array([ann["imageWidth"], ann["imageHeight"]], float)
    lines = []
    for s in ann["shapes"]:
        p = np.asarray(s["points"], float)
        if s.get("shape_type", "polygon") != "polygon" or len(p) < 3:
            continue
        lines.append("0 " + " ".join(f"{v:.6f}" for v in np.clip(p / wh, 0, 1).ravel()))
    return lines


def prepare(root: Path) -> Path:
    for split in SPLITS:
        labels = root / split / "labels"
        labels.mkdir(exist_ok=True)
        keep, skipped = [], []
        for img in sorted((root / split / "images").iterdir()):
            a = root / split / "annotations" / f"{img.stem}.json"
            if not a.exists():
                skipped.append(f"{img.name}: no annotation"); continue
            ann = json.loads(a.read_text(encoding="utf-8"))
            with Image.open(img) as im:
                size = ImageOps.exif_transpose(im).size  # what cv2.imread hands the trainer
            if size != (ann["imageWidth"], ann["imageHeight"]):
                skipped.append(f"{img.name}: image {size} vs annotation {ann['imageWidth'], ann['imageHeight']}"); continue
            (labels / f"{img.stem}.txt").write_text("\n".join(labelme_to_yolo(ann)))
            keep.append(str(img))
        (root / f"{split}.txt").write_text("\n".join(keep))
        print(f"{split}: {len(keep)} images, skipped {len(skipped)}", *skipped[:10], sep="\n  ", flush=True)
    data = root / "climbinst.yaml"
    data.write_text(f"path: {root}\ntrain: train.txt\nval: validation.txt\ntest: test.txt\nnames:\n  0: hold\n")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, help="ClimbInst folder (downloaded here if empty)")
    ap.add_argument("--data", type=Path, help="ready YOLO-seg data yaml with a test split, instead of --root")
    ap.add_argument("--hsv-h", type=float, default=0.015)
    ap.add_argument("--degrees", type=float, default=0.0)
    ap.add_argument("--model", default="yolo11x-seg.pt")
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=6, help="total over GPUs; 8 at 2048 filled 136 of 143 GB on one H200")
    ap.add_argument("--device", default="3", help="'3' or '3,4' (DDP)")
    ap.add_argument("--project", type=Path, default=Path("runs/holdseg"))
    ap.add_argument("--name", default="climbinst")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of train images (quick trials)")
    a = ap.parse_args()
    if a.data:
        data = a.data
    else:
        if not (a.root / "train").exists():
            from huggingface_hub import snapshot_download
            snapshot_download("ClimbVision/ClimbInst", repo_type="dataset", local_dir=a.root, max_workers=16)
        data = prepare(a.root)
    from ultralytics import YOLO
    model = YOLO(a.model)
    # max_det: walls have 100-200+ holds, the default 300 would cut validation on dense images.
    model.train(data=str(data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device, project=str(a.project.resolve()),
                name=a.name, patience=30, max_det=1000, fraction=a.fraction, workers=16, plots=True,
                hsv_h=a.hsv_h, degrees=a.degrees)
    model.val(data=str(data), split="test", imgsz=a.imgsz, max_det=1000, batch=4, device=a.device.split(",")[0],
              project=str(a.project.resolve()), name=f"{a.name}_test")


if __name__ == "__main__":
    main()
