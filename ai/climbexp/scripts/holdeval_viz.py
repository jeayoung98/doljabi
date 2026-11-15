"""Draw the hold model's output on the hand-labelled eval frames for a look by eye (11/12).

Left panel, detection (match as holdeval_score: mask IoU >= 0.5): green = prediction matching a label, yellow =
prediction with no label, red = label the model missed, grey box = climber, grey thin = prediction inside the climber
box or an 'ignore' region (left out of scoring), blue thick = prediction over 1% of the frame, kept as a volume
(11/12; segsmall dropped them), magenta thin = prediction dropped by --people-weights (on a person).
Right panel, colour: each kept prediction filled with nextmove_colour --robust's reading (outline eroded, climber box
left out, median); the dot in its middle is the old reading (mean over the whole outline). One frame only here, so the
multi-frame part of --robust is not shown.
Usage (server): python scripts/holdeval_viz.py --root ~/dolj/holdeval_root --labels ~/dolj/holdeval_labels_done
  --model runs/holdseg/finetune_ours/weights/best.pt --out ~/dolj/holdeval_viz
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from holdeval_score import Shape, frame_shapes, match
from nextmove_colour import frame_colours, hold_pixels

BIG = 0.01  # volumes: outlines over 1% of the frame (holds_reseg --volume-area)


def bgr(lab8) -> tuple:
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[np.clip(lab8, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--height", type=int, default=1600, help="panel height in the saved image")
    ap.add_argument("--people-weights", help="as holds_reseg: drop predictions on any person")
    ap.add_argument("--people-overlap", type=float, default=0.3)
    a = ap.parse_args()
    from ultralytics import YOLO
    from holds_reseg import outside_people, people_mask
    from holdft_kit import mask_polygons
    model = YOLO(a.model)
    people = YOLO(a.people_weights) if a.people_weights else None
    man = pd.read_csv(a.root / "manifest.csv").set_index("video")
    a.out.mkdir(parents=True, exist_ok=True)
    for jp in sorted(a.labels.glob("*.json")):
        v = jp.stem
        img = cv2.imread(str(a.root / "frames" / f"{v}.jpg"))
        ann = json.loads(jp.read_text(encoding="utf-8"))
        h, w, excl, labels = frame_shapes(ann, man.loc[v])
        r = model.predict(img, conf=a.conf, imgsz=a.imgsz, device="0", retina_masks=True, verbose=False)[0]
        polys = [p.astype(np.float32) for p in mask_polygons(r) if p is not None]  # largest piece; masks.xy zigzags across split masks
        on_person = []
        if people is not None:
            dets = [{"bbox_px": [*p.min(0), *p.max(0)], "polygon_px": p.tolist()} for p in polys]
            ok = {id(d) for d in outside_people(dets, people_mask(people, img, "0"), a.people_overlap)}
            on_person = [p for p, d in zip(polys, dets) if id(d) not in ok]
            polys = [p for p, d in zip(polys, dets) if id(d) in ok]
        shapes = [Shape(p, h, w) for p in polys]
        big = [s.area > BIG * h * w for s in shapes]
        keep = [i for i, s in enumerate(shapes) if s.frac_in(excl) <= 0.5]
        lab_keep = [(c, s) for c, s in labels if s.frac_in(excl) <= 0.5]
        m = match([s for _, s in lab_keep], [shapes[i] for i in keep])
        hit_l, hit_p = {i for i, _, _ in m}, {keep[j] for _, j, _ in m}

        det = img.copy()
        th = max(2, h // 600)
        cl = man.loc[v]
        cv2.rectangle(det, (int(cl.climber_x0), int(cl.climber_y0)), (int(cl.climber_x1), int(cl.climber_y1)), (160, 160, 160), th)
        kept = set(keep)
        for i, p in enumerate(polys):  # grey thin: inside the climber box or an 'ignore' region (not scored)
            col = (255, 120, 0) if big[i] else (0, 200, 0) if i in hit_p else (0, 230, 255) if i in kept else (170, 170, 170)
            cv2.polylines(det, [np.round(p).astype(np.int32)], True, col, th if i in kept else 1)
        for p in on_person:
            cv2.polylines(det, [np.round(p).astype(np.int32)], True, (255, 0, 255), 1)
        # labels in frame_shapes order (Shape keeps only the mask, so the outline comes from the label points)
        missed = [sh for sh in ann["shapes"] if sh["label"] in ("hold", "downhold", "volume") and len(sh["points"]) >= 3]
        missed = [sh for sh, (_, s) in zip(missed, labels) if s.frac_in(excl) <= 0.5]
        for i, sh in enumerate(missed):
            if i not in hit_l:
                cv2.polylines(det, [np.round(np.asarray(sh["points"])).astype(np.int32)], True, (0, 0, 255), th * 2)

        lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        holds = [{"hold_id": i, "bbox_px": [*np.asarray(polys[i]).min(0), *np.asarray(polys[i]).max(0)], "polygon_px": polys[i].tolist()} for i in keep]
        person = (cl.climber_x0, cl.climber_y0, cl.climber_x1, cl.climber_y1)
        new = frame_colours(lab_img, hold_pixels(holds, h, w), person, None)
        colr = (img * 0.35).astype(np.uint8)
        for i in keep:
            p = np.round(polys[i]).astype(np.int32)
            vis, allpx = new.get(i, (None, None))
            if allpx is None:
                continue
            cv2.fillPoly(colr, [p], bgr(vis if vis is not None else allpx))
            cv2.polylines(colr, [p], True, (0, 0, 0), 1)
            mk = np.zeros((h, w), np.uint8); cv2.fillPoly(mk, [p], 1)
            old = lab_img[mk > 0].mean(0)
            cx, cy = np.round(p.mean(0)).astype(int)
            rad = max(3, int(0.25 * min(np.ptp(p[:, 0]), np.ptp(p[:, 1]))))
            cv2.circle(colr, (cx, cy), rad, bgr(old), -1); cv2.circle(colr, (cx, cy), rad, (0, 0, 0), 1)

        s = a.height / h
        both = np.hstack([cv2.resize(x, (int(w * s), a.height), interpolation=cv2.INTER_AREA) for x in (det, colr)])
        n_lab = len(lab_keep)
        txt = (f"{v}: labels {n_lab}, found {len(hit_l)} ({len(hit_l) / max(n_lab, 1):.0%}), preds kept {len(keep)} "
               f"(unmatched {len(keep) - len(hit_p)}), dropped >1% frame {sum(big)}")
        cv2.putText(both, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
        cv2.putText(both, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        cv2.imwrite(str(a.out / f"{v}.jpg"), both, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(txt, flush=True)


if __name__ == "__main__":
    main()
