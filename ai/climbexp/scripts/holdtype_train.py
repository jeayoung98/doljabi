"""Hold type classifier on single-hold crops from orackgarock_v2 (Roboflow, CC BY 4.0, 6 types).

Hold finding and outlines come from the segmentation model (holdseg_train.py, ClimbInst); this only names the type
of each found hold. orackgarock is mostly product shots tiled 2x2, holds filling the frame, so a detector trained
on it does not transfer to whole-wall frames, but its close-ups suit a crop classifier. Training and use see the
same input: the hold's box with PAD context, pixels outside the outline painted grey (wall and panel art are not
type information). Hue is augmented over the full circle: colour marks the route, not the type.
  crops: <out>/{train,val,test}/<type>/<image>_<k>.jpg from the YOLO-seg labels (valid -> val)
  train: yolo11x-cls (largest classifier in ultralytics 8.3.94), test split scored at the end
"""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

NAMES = ["crimp", "jug", "pinch", "pocket", "sloper", "volume"]
SPLITS = {"train": "train", "valid": "val", "test": "test"}
PAD, MIN_PX, GREY = 0.15, 12, 114


def crop_hold(img: np.ndarray, poly: np.ndarray, pad: float = PAD) -> np.ndarray:
    """Box around the outline (px) with pad * longer side of context, outside the outline grey."""
    h, w = img.shape[:2]
    lo, hi = poly.min(0), poly.max(0)
    m = pad * (hi - lo).max()
    x0, y0 = np.maximum(np.floor(lo - m), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(hi + m) + 1, [w, h]).astype(int)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    out = np.where(mask[..., None] > 0, img, GREY).astype(np.uint8)
    return out[y0:y1, x0:x1]


def label_polygons(text: str, w: int, h: int) -> list[tuple[int, np.ndarray]]:
    """YOLO-seg lines -> (class, polygon px); a box line (cx cy bw bh) becomes its rectangle."""
    out = []
    for line in text.splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, xy = int(v[0]), np.asarray(v[1:], float)
        if len(xy) == 4:
            cx, cy, bw, bh = xy
            xy = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, cx - bw / 2, cy + bh / 2])
        out.append((c, xy.reshape(-1, 2) * [w, h]))
    return out


def crop_image(img_path: Path, out: Path, split: str) -> int:
    img = cv2.imread(str(img_path))
    lab = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if img is None or not lab.exists():
        return 0
    n = 0
    for k, (c, poly) in enumerate(label_polygons(lab.read_text(), img.shape[1], img.shape[0])):
        if (poly.max(0) - poly.min(0)).max() < MIN_PX:
            continue
        cv2.imwrite(str(out / split / NAMES[c] / f"{img_path.stem}_{k}.jpg"), crop_hold(img, poly))
        n += 1
    return n


def build_crops(src: Path, out: Path) -> None:
    for src_split, split in SPLITS.items():
        for name in NAMES:
            (out / split / name).mkdir(parents=True, exist_ok=True)
        imgs = sorted((src / src_split / "images").iterdir())
        with Pool(32) as pool:
            n = sum(pool.map(partial(crop_image, out=out, split=split), imgs, chunksize=16))
        print(f"{split}: {len(imgs)} images -> {n} crops", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="orackgarock_v2 export (train/valid/test with images, labels)")
    ap.add_argument("--out", type=Path, required=True, help="crop dataset folder (built if missing)")
    ap.add_argument("--model", default="yolo11x-cls.pt")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="3")
    ap.add_argument("--project", type=Path, default=Path("runs/holdtype"))
    ap.add_argument("--name", default="orackgarock_x_cls")
    a = ap.parse_args()
    if not (a.out / "train").exists():
        build_crops(a.src, a.out)
    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(data=str(a.out), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device, patience=15,
                workers=16, hsv_h=0.5, project=str(a.project.resolve()), name=a.name)
    model.val(data=str(a.out), split="test", imgsz=a.imgsz, batch=a.batch, device=a.device.split(",")[0],
              project=str(a.project.resolve()), name=f"{a.name}_test")


if __name__ == "__main__":
    main()
