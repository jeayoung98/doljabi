"""Score volume rules on the hand-labelled eval frames (11/12): which predicted outlines are volumes.

The hold model's outlines (as holdeval_viz, climber box and 'ignore' regions left out) are matched one-to-one to the
labels (holdeval_score.match, mask IoU >= 0.5); a prediction is a true volume when its label is a 'volume'.
Rules: size = outline over 1% of the frame (holds_reseg --volume-area); carry = route_plan.carried with the frame's
colour reading (nextmove_colour, one frame) dropping holds of V's colour inside it (pieces of a big hold detected
twice); carry, no colour = route_plan.carried as it is (no guard since 11/12).
Precision over the outlines a rule calls volumes, recall over the labelled volumes and over those the model found
as one outline (a volume the model splits or misses no rule can find).
--out draws: labelled volumes red, carried's volumes (no colour guard) blue (thick when right), the holds carried green.
Usage (server): python scripts/volume_score.py --root ~/dolj/holdeval_root --labels ~/dolj/holdeval_labels_done
  --model runs/holdseg/finetune_ours/weights/best.pt --people-weights models/yolo11x-seg.pt --out ~/dolj/volume_score
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from holdeval_score import Shape, frame_shapes, match
from nextmove_colour import frame_colours, hold_pixels
from nextmove_goal import same_colour
import route_plan as RP
from route_plan import carried


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--people-weights")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--vol-min", type=float, nargs="*", default=[], help="also score these route_plan.VOL_MIN floors")
    a = ap.parse_args()
    from ultralytics import YOLO
    from holds_reseg import outside_people, people_mask
    from holdft_kit import mask_polygons
    model, people = YOLO(a.model), YOLO(a.people_weights) if a.people_weights else None
    man = pd.read_csv(a.root / "manifest.csv").set_index("video")
    tot = {r: [0, 0] for r in ("size", "carry", "carry, no colour", *(f"floor {m:g}" for m in a.vol_min))}  # true volumes called, outlines called
    n_vol = n_found = 0
    hit = {r: 0 for r in tot}
    for jp in sorted(a.labels.glob("*.json")):
        v = jp.stem
        img = cv2.imread(str(a.root / "frames" / f"{v}.jpg"))
        h, w, excl, labels = frame_shapes(json.loads(jp.read_text(encoding="utf-8")), man.loc[v])
        r = model.predict(img, conf=a.conf, imgsz=a.imgsz, device="0", retina_masks=True, verbose=False)[0]
        polys = [p.astype(np.float32) for p in mask_polygons(r) if p is not None]  # largest piece; masks.xy zigzags across split masks
        if people is not None:
            dets = [{"bbox_px": [*p.min(0), *p.max(0)], "polygon_px": p.tolist()} for p in polys]
            ok = {id(d) for d in outside_people(dets, people_mask(people, img, "0"), 0.3)}
            polys = [p for p, d in zip(polys, dets) if id(d) in ok]
        shapes = [Shape(p, h, w) for p in polys]
        keep = [i for i, s in enumerate(shapes) if s.frac_in(excl) <= 0.5]
        lab_keep = [(c, s) for c, s in labels if s.frac_in(excl) <= 0.5]
        m = match([s for _, s in lab_keep], [shapes[i] for i in keep])
        is_vol = {keep[j]: lab_keep[i][0] == "volume" for i, j, _ in m}
        holds = [{"hold_id": i, "bbox_px": [*polys[i].min(0), *polys[i].max(0)], "polygon_px": polys[i].tolist()} for i in keep]
        cl = man.loc[v]
        px = frame_colours(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), hold_pixels(holds, h, w),
                           (cl.climber_x0, cl.climber_y0, cl.climber_x1, cl.climber_y1), None)
        col = {k: (vis if vis is not None else allpx) for k, (vis, allpx) in px.items() if allpx is not None}
        on = carried(holds)
        same = lambda k, v: k in col and v in col and same_colour(col[k], col[v])
        guarded = {v for v, ks in on.items() if any(not same(k, v) or cv2.pointPolygonTest(polys[v], tuple(map(float, polys[k].mean(0))), False) < 0 for k in ks)}
        called = {"size": {i for i in keep if shapes[i].area > 0.01 * h * w}, "carry": guarded, "carry, no colour": set(on)}
        for mn in a.vol_min:
            RP.VOL_MIN, keep_min = mn, RP.VOL_MIN
            called[f"floor {mn:g}"] = set(carried(holds))
            RP.VOL_MIN = keep_min
        med = np.median([shapes[i].area for i in keep])
        print(v, "true volumes / median outline area:", sorted(round(shapes[i].area / med, 1) for i in keep if is_vol.get(i)))
        nv = sum(c == "volume" for c, _ in lab_keep); nf = sum(is_vol.values())
        n_vol += nv; n_found += nf
        line = f"{v}: labelled volumes {nv}, found as one outline {nf}"
        for rule, s in called.items():
            t = sum(is_vol.get(i, False) for i in s)
            tot[rule][0] += t; tot[rule][1] += len(s)
            line += f" | {rule} {t}/{len(s)}"
        print(line, flush=True)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            out = (img * 0.5).astype(np.uint8)
            th = max(2, h // 600)
            for c, s in lab_keep:
                if c == "volume":
                    cs, _ = cv2.findContours(s.m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(out, cs, -1, (0, 0, 255), th, offset=(int(s.x0), int(s.y0)))
            for k, hs_on in on.items():
                cv2.polylines(out, [np.round(polys[k]).astype(np.int32)], True, (255, 120, 0), th * 2 if is_vol.get(k) else th)
                for i in hs_on:
                    cv2.polylines(out, [np.round(polys[i]).astype(np.int32)], True, (0, 220, 0), th)
            cv2.putText(out, line, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(str(a.out / f"{v}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"labelled volumes {n_vol}, found as one outline {n_found}")
    for rule, (t, n) in tot.items():
        print(f"  {rule:16s} precision {t}/{n} = {t / max(n, 1):.0%}, recall {t}/{n_vol} = {t / max(n_vol, 1):.0%} "
              f"(of the found {t / max(n_found, 1):.0%})")


if __name__ == "__main__":
    main()
