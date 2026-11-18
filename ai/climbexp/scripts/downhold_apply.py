"""Downhold scores for every corpus hold (11/12): downhold_test.py's best features as a working stage.

Train: every hold / downhold polygon of the fine-tuning kit (LabelMe, label "downhold" vs "hold"), feature = the hold
type classifier's embedding of the masked crop (holdtype_train.crop_hold), logistic regression (C 0.1, balanced).
Threshold: out-of-fold (one recording date out) probabilities, the lowest threshold with precision >= --precision.
Apply: each video's holds.json outlines on the frame at the first skeleton time (holds are in that frame's px; a
climber over a hold there spoils its crop), the same crop and embedding. Writes <root>/_nextmove/downhold.json:
{"threshold": t, "oof": {...}, "p": {video: {hold_id: p}}}; route_feet.py --drop-downhold drops holds with p >= t.
Usage (server): PYTHONPATH=~/dolj/pylib python scripts/downhold_apply.py --kit ~/dolj/holdft_done
  --cls runs/holdtype/orackgarock_x_cls/weights/best.pt --config <root>/config.yaml
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from climbexp.config import load_config
from climbexp.io_video import frames_at
from holdft_kit import recording_date
from holdtype_train import crop_hold


def embed(cls, img, polys, device) -> np.ndarray:
    out = []
    for i in range(0, len(polys), 64):
        emb = cls.embed([crop_hold(img, p) for p in polys[i:i + 64]], imgsz=224, device=device, verbose=False)
        out.append(np.vstack([t.cpu().numpy().reshape(-1, t.shape[-1]) for t in emb]))
    return np.vstack(out) if out else np.zeros((0, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--cls", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--precision", type=float, default=0.8)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    from ultralytics import YOLO
    cls = YOLO(str(a.cls))
    X, y, g = [], [], []
    for jp in sorted(a.kit.glob("*.json")):
        ann = json.loads(jp.read_text(encoding="utf-8"))
        img = cv2.imread(str(jp.with_suffix(".jpg")))
        shapes = [s for s in ann["shapes"] if s["label"] in ("hold", "downhold") and len(s["points"]) >= 3]
        if not shapes:
            continue
        X.append(embed(cls, img, [np.asarray(s["points"], float) for s in shapes], a.device))
        y += [s["label"] == "downhold" for s in shapes]
        g += [recording_date(jp.stem) or jp.stem] * len(shapes)
    X, y, g = np.vstack(X), np.array(y), np.array(g)
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
    oof = np.zeros(len(y))
    for d in np.unique(g):
        te = g == d
        if y[~te].sum():
            oof[te] = clf().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    ok = np.where(prec[:-1] >= a.precision)[0]
    t = float(thr[ok[0]]) if len(ok) else 1.0
    stats = {"holds": int(len(y)), "downholds": int(y.sum()), "auc": float(roc_auc_score(y, oof)),
             "ap": float(average_precision_score(y, oof)), "threshold": t,
             "precision": float(prec[ok[0]]) if len(ok) else None, "recall": float(rec[ok[0]]) if len(ok) else 0.0}
    print("kit (one date out):", stats, flush=True)
    model = clf().fit(X, y)
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    res, n, flagged = {}, 0, 0
    for b in sorted(p for p in out_dir.iterdir() if (p / "holds.json").exists() and (p / "meta.json").exists()):
        hs = [h for h in json.loads((b / "holds.json").read_text(encoding="utf-8")) if h.get("polygon_px")]
        if not hs:
            continue
        meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
        t0 = pd.read_parquet(b / "skeleton.parquet", columns=["timestamp_ms"]).timestamp_ms.min()
        img = frames_at(meta["source_path"], [float(t0)])
        if not img or img[0] is None:
            continue
        p = model.predict_proba(embed(cls, img[0], [np.asarray(h["polygon_px"], float) for h in hs], a.device))[:, 1]
        res[b.name] = {h["hold_id"]: round(float(q), 4) for h, q in zip(hs, p)}
        n += len(p); flagged += int((p >= t).sum())
    print(f"{len(res)} videos, {n} holds, {flagged} ({flagged / max(n, 1):.1%}) at or over the threshold {t:.3f}")
    (out_dir / "_nextmove" / "downhold.json").write_text(json.dumps({"threshold": t, "kit": stats, "p": res}), encoding="utf-8")


if __name__ == "__main__":
    main()
