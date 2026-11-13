"""Hand-contact labelling kit (11/12): which hold is the hand really on, to score the contact step independently of colour.

Videos: --n of those with a start and a top (as colour_check.py), evenly spaced by name. Items: every run of a hand on
one hold (contacts.parquet, inside the labelled segments, >= TOP_MIN_FRAMES frames; at most --per-video per video,
evenly spaced); the frame in the middle of the run. Each item image: left, a crop around the hand with the holds near
it outlined and numbered by distance from the hand (the contact step's own choice is not marked); right, the whole
frame with the crop box. Hand point = mean of wrist, index, pinky, thumb (cyan cross), wrist = small dot.
Output <out>/img/<item>.jpg and <out>/items.json (item, video, frame, limb, assigned hold, candidate hold ids).
Usage (server): python scripts/contact_label_kit.py --config <root>/config.yaml --labels lab_labels.csv --n 15 --out dir
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.camera import applied_homographies, homography_lookup, into_reference
from climbexp.config import load_config
from climbexp.io_video import frames_at
from nextmove_goal import TOP_MIN_FRAMES, hand_samples, read_labels
from route_feet import Wall, observed, segments_of

PALETTE = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255), (180, 0, 255)]
K, CROP = 8, 520


def poly(hd) -> np.ndarray:
    x0, y0, x1, y1 = hd["bbox_px"]
    return np.asarray(hd["polygon_px"] or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def runs(c: pd.DataFrame) -> list:
    """(limb, hold, first, last) runs of one hand on one hold (gaps up to 2 frames bridged)."""
    out = []
    for limb, g in c.groupby("limb"):
        g = g.sort_values("frame_idx")
        new = (g.h != g.h.shift()) | (g.frame_idx.diff() > 3)
        for _, r in g.groupby(new.cumsum()):
            if len(r) >= TOP_MIN_FRAMES:
                out.append((limb, r.h.iloc[0], int(r.frame_idx.iloc[0]), int(r.frame_idx.iloc[-1])))
    return sorted(out, key=lambda x: x[2])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--per-video", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    _, holds, _, _, tops = hand_samples(out_dir, labels)
    ok = []
    for v, (top, _) in sorted(tops.items()):
        segs = segments_of(out_dir, v, labels) if v in holds else []
        if len(segs) and observed(out_dir, v, Wall(holds[v], {}), segs)[0] is not None:
            ok.append((v, segs))
    pick = [ok[i] for i in np.unique(np.linspace(0, len(ok) - 1, a.n).round().astype(int))]
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for v, segs in pick:
        b = out_dir / v
        meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
        h, w = int(meta["height"]), int(meta["width"])
        hv = {hd["hold_id"]: hd for hd in json.loads((b / "holds.json").read_text(encoding="utf-8"))}
        P = {k: poly(hd) for k, hd in hv.items()}
        reg = meta["camera_motion"] == "registered" and (b / "camera.parquet").exists()
        H = homography_lookup(applied_homographies(pd.read_parquet(b / "camera.parquet"), meta["camera_motion"])) if reg else None
        sk = pd.read_parquet(b / "skeleton.parquet", columns=["frame_idx", "timestamp_ms", "landmark_name", "x_px", "y_px"])
        t_of = sk.groupby("frame_idx").timestamp_ms.first()
        c = pd.read_parquet(b / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
        c = c.assign(h=c.hold_id.where(c.inferred_hold.isna(), c.inferred_hold))
        f = c.frame_idx.to_numpy()[:, None]
        c = c[((f >= segs[:, 0]) & (f <= segs[:, 1])).any(1) & c.limb.isin(["LH", "RH"]) & c.h.isin(list(hv))]
        rs = runs(c)
        rs = [rs[i] for i in np.unique(np.linspace(0, len(rs) - 1, min(a.per_video, len(rs))).round().astype(int))] if rs else []
        for limb, hid, f0, f1 in rs:
            fi = (f0 + f1) // 2
            fi = int(t_of.index[np.abs(t_of.index - fi).argmin()])
            img = frames_at(meta["source_path"], [float(t_of[fi])])
            if not img or img[0].shape[:2] != (h, w):
                continue
            img = into_reference(img[0], H(fi)) if reg else img[0]
            side = "left" if limb == "LH" else "right"
            s = sk[sk.frame_idx == fi].set_index("landmark_name")
            pts = s.reindex([f"{side}_{p}" for p in ("wrist", "index", "pinky", "thumb")])[["x_px", "y_px"]].dropna().to_numpy()
            if not len(pts):
                continue
            hand, wrist = pts.mean(0), pts[0]
            body = s[["x_px", "y_px"]].to_numpy()
            half = max(150.0, 0.35 * float(np.ptp(body[:, 1]))) if len(body) else 250.0
            dist = {k: -cv2.pointPolygonTest(p, (float(hand[0]), float(hand[1])), True) for k, p in P.items()}
            near = [k for k in sorted(dist, key=dist.get) if dist[k] <= half][:K]
            if hid not in near:
                near = near[:K - 1] + [hid]
                near = sorted(near, key=dist.get)
            x0, y0 = int(max(hand[0] - half, 0)), int(max(hand[1] - half, 0))
            x1, y1 = int(min(hand[0] + half, w)), int(min(hand[1] + half, h))
            crop = img.copy()
            th = max(2, int(half / 120))
            for n, k in enumerate(near):
                col = PALETTE[n % len(PALETTE)]
                cv2.polylines(crop, [np.round(P[k]).astype(np.int32)], True, col, th)
                cx, cy = P[k].mean(0)
                cx, cy = int(np.clip(cx, x0 + 10, x1 - 30)), int(np.clip(cy, y0 + 30, y1 - 10))
                cv2.putText(crop, str(n + 1), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, th * 0.6, (0, 0, 0), th * 3)
                cv2.putText(crop, str(n + 1), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, th * 0.6, (255, 255, 255), th)
            hx, hy = int(hand[0]), int(hand[1])
            cv2.drawMarker(crop, (hx, hy), (255, 255, 0), cv2.MARKER_CROSS, th * 8, th)
            cv2.circle(crop, (int(wrist[0]), int(wrist[1])), th * 2, (255, 255, 0), -1)
            left = cv2.resize(crop[y0:y1, x0:x1], (CROP, int(CROP * (y1 - y0) / max(x1 - x0, 1))))
            ctx = img.copy()
            cv2.rectangle(ctx, (x0, y0), (x1, y1), (255, 255, 0), max(3, h // 300))
            ctx = cv2.resize(ctx, (int(w * left.shape[0] / h), left.shape[0]))
            item = f"{v}__{limb}_{fi}"
            cv2.imwrite(str(a.out / "img" / f"{item}.jpg"), np.hstack([left, ctx]), [cv2.IMWRITE_JPEG_QUALITY, 85])
            items.append({"item": item, "video": v, "frame": fi, "limb": limb, "assigned": hid, "candidates": near,
                          "run_frames": f1 - f0 + 1})
        print(f"{v}: {len([i for i in items if i['video'] == v])} items", flush=True)
    (a.out / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} items from {len(pick)} videos")


if __name__ == "__main__":
    main()
