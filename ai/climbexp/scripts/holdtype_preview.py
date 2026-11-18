"""Draw hold seg outlines coloured by the type classifier on wall frames, for a qualitative check on our gyms.

Same crop as training (holdtype_train.crop_hold). Writes <out>/<stem>.jpg (long side LONG px), <out>/holds.csv
(frame, hold, type, conf, area_px) and <out>/sheet.jpg (all frames tiled), and prints the type counts.
--typer adds the team typer's type per hold the way the pipeline matches it (best box IoU >= MATCH_IOU, else "none";
imgsz/iou inherited from the holds config) and prints the cross-tab and agreement on matched holds.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from holdft_kit import mask_polygons
from holdtype_train import NAMES, crop_hold

COLOURS = {"crimp": (0, 0, 255), "jug": (0, 200, 0), "pinch": (255, 128, 0), "pocket": (255, 0, 255),
           "sloper": (0, 220, 255), "volume": (255, 255, 255)}  # BGR
LONG, MATCH_IOU = 1600, 0.3


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of each xyxy box in a against each in b."""
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(hi - lo, 0, None).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)


def typer_types(typer, img: np.ndarray, boxes: np.ndarray, device: str) -> list[str]:
    r = typer.predict(img, imgsz=2560, conf=0.25, iou=0.7, max_det=1000, device=device, verbose=False)[0]
    if not len(boxes) or not len(r.boxes):
        return ["none"] * len(boxes)
    iou = box_iou(boxes, r.boxes.xyxy.cpu().numpy())
    cls = r.boxes.cls.cpu().numpy().astype(int)
    return [r.names[cls[j]].lower() if iou[i, j] >= MATCH_IOU else "none" for i, j in enumerate(iou.argmax(1))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=Path, required=True, help="folder of .jpg wall frames")
    ap.add_argument("--seg", type=Path, required=True)
    ap.add_argument("--cls", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--device", default="0")
    ap.add_argument("--typer", type=Path, help="team typer seg model (hold_seg_orackgarock.pt) to compare against")
    a = ap.parse_args()
    from ultralytics import YOLO
    seg, cls = YOLO(str(a.seg)), YOLO(str(a.cls))
    typer = YOLO(str(a.typer)) if a.typer else None
    a.out.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for path in sorted(a.frames.glob("*.jpg"))[:a.n]:
        img = cv2.imread(str(path))
        r = seg.predict(img, imgsz=2048, conf=0.25, max_det=1000, retina_masks=True, device=a.device, verbose=False)[0]
        polys = [p for p in mask_polygons(r) if p is not None]
        crops = [crop_hold(img, p) for p in polys]
        probs = [c.probs for c in cls.predict(crops, imgsz=224, device=a.device, verbose=False)] if crops else []
        boxes = np.array([np.r_[p.min(0), p.max(0)] for p in polys]).reshape(-1, 4)
        team = typer_types(typer, img, boxes, a.device) if typer else [None] * len(polys)
        s = LONG / max(img.shape[:2])
        vis = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for k, (p, pr) in enumerate(zip(polys, probs)):
            name, conf = NAMES[pr.top1], float(pr.top1conf)
            q = np.round(p * s).astype(np.int32)
            cv2.polylines(vis, [q], True, COLOURS[name], 2)
            cv2.putText(vis, f"{name[:2]}{conf * 100:.0f}", tuple(q.min(0)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        COLOURS[name], 1, cv2.LINE_AA)
            rows.append(dict(frame=path.stem, hold=k, type=name, conf=round(conf, 3), team=team[k],
                             area_px=round(float(cv2.contourArea(p.astype(np.float32))))))
        cv2.imwrite(str(a.out / path.name), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles.append(cv2.resize(vis, (800, round(800 * vis.shape[0] / vis.shape[1]))))
        print(path.stem, len(polys), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "holds.csv", index=False)
    print(df.groupby("type").conf.agg(["count", "median"]).to_string())
    print("conf < 0.5:", round((df.conf < 0.5).mean(), 3))
    if typer:
        print(pd.crosstab(df.type, df.team, margins=True).to_string())
        m = df[df.team != "none"]
        p_o = (m.type == m.team).mean()
        p_e = (m.type.value_counts(normalize=True) * m.team.value_counts(normalize=True)).sum()
        print(f"matched {len(m)}/{len(df)}, agreement {p_o:.3f}, kappa {(p_o - p_e) / (1 - p_e):.3f}")
        hi = m[m.conf >= 0.8]
        print(f"conf >= 0.8: {len(hi)} holds, agreement {(hi.type == hi.team).mean():.3f}")
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    cv2.imwrite(str(a.out / "sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
