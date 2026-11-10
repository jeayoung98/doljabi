"""Can a downhold (hold set aside for climbing down) be told from a route hold? Leave-one-date-out test on the
fine-tuning kit labels (label "downhold" vs "hold"), before deciding whether the seg model or a separate stage
should learn it. Per labelled polygon:
  geom: centroid x, y (fraction of frame), log area fraction, box aspect
  colour: mean and std of Lab inside the outline
  crop: hold classifier embedding of the masked crop (holdtype_train.crop_hold, as in training)
  context: same embedding of the unmasked crop with one hold size of context on each side
Logistic regression per feature set, folds by recording date (undated videos one fold each). Prints pooled AUC and
average precision (chance = downhold share) and recall at 80% precision.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from holdft_kit import recording_date
from holdtype_train import crop_hold


def colour(img: np.ndarray, poly: np.ndarray) -> np.ndarray:
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[mask > 0].astype(float)
    return np.r_[lab.mean(0), lab.std(0)]


def context_crop(img: np.ndarray, poly: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    lo, hi = poly.min(0), poly.max(0)
    m = (hi - lo).max()
    x0, y0 = np.maximum(np.floor(lo - m), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(hi + m) + 1, [w, h]).astype(int)
    return img[y0:y1, x0:x1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", type=Path, required=True, help="folder of <video>.jpg + labelled <video>.json")
    ap.add_argument("--cls", type=Path, required=True, help="hold type classifier (embedding source)")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    from ultralytics import YOLO
    cls = YOLO(str(a.cls))
    feats = {k: [] for k in ("geom", "colour", "crop", "context")}
    y, groups = [], []
    for jp in sorted(a.kit.glob("*.json")):
        ann = json.loads(jp.read_text(encoding="utf-8"))
        img = cv2.imread(str(jp.with_suffix(".jpg")))
        h, w = img.shape[:2]
        shapes = [s for s in ann["shapes"] if s["label"] in ("hold", "downhold") and len(s["points"]) >= 3]
        polys = [np.asarray(s["points"], float) for s in shapes]
        for p in polys:
            lo, hi = p.min(0), p.max(0)
            area = cv2.contourArea(p.astype(np.float32))
            feats["geom"].append([p[:, 0].mean() / w, p[:, 1].mean() / h, np.log(max(area, 1) / (w * h)),
                                  np.log((hi[0] - lo[0] + 1) / (hi[1] - lo[1] + 1))])
            feats["colour"].append(colour(img, p))
        for key, fn in (("crop", crop_hold), ("context", context_crop)):
            emb = cls.embed([fn(img, p) for p in polys], imgsz=224, device=a.device, verbose=False)
            e = np.vstack([t.cpu().numpy().reshape(-1, t.shape[-1]) for t in emb])  # per image or per batch
            assert len(e) == len(polys), (len(e), len(polys))
            feats[key] += list(e)
        y += [s["label"] == "downhold" for s in shapes]
        groups += [recording_date(jp.stem) or jp.stem] * len(shapes)
        print(jp.stem, len(shapes), sum(s["label"] == "downhold" for s in shapes), flush=True)
    y, groups = np.array(y), np.array(groups)
    print(f"{len(y)} holds, {y.sum()} downholds ({y.mean():.3f}), {len(set(groups))} date folds")
    sets = {k: [k] for k in feats} | {"geom+colour": ["geom", "colour"], "all": list(feats)}
    for name, keys in sets.items():
        x = np.hstack([np.asarray(feats[k], float) for k in keys])
        p = np.zeros(len(y))
        for g in np.unique(groups):
            te = groups == g
            if y[~te].sum() == 0:
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
            p[te] = clf.fit(x[~te], y[~te]).predict_proba(x[te])[:, 1]
        prec, rec, _ = precision_recall_curve(y, p)
        print(f"{name:12s} AUC {roc_auc_score(y, p):.3f}  AP {average_precision_score(y, p):.3f}  "
              f"recall@P0.8 {rec[prec >= 0.8].max():.3f}")


if __name__ == "__main__":
    main()
