"""Score hold models on the hand-labelled eval frames (data/processed/_holdeval, README.md "채점").

A prediction matches a label when their mask IoU >= IOU (one-to-one, greedy by IoU). Labels and predictions with more
than half their area inside the climber box (manifest, or a hand-drawn 'climber' rectangle) or an 'ignore' polygon
are left out. Recall per label class (hold = hold + downhold, volume), small-hold recall (holds in the smallest third
by area), precision over all kept predictions, and outline quality of the matches: mask IoU and mean boundary
distance in px (both frames' boundaries, symmetric). Box-only predictions (--boxes, the pipeline's YOLO boxes in pred/)
are scored box against the label's bounding box, so their numbers are not comparable outline-for-outline.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IOU, PAD = 0.5, 2


class Shape:
    """A filled polygon kept as a crop: x0, y0 and the boolean mask under them."""

    def __init__(self, pts, h: int, w: int):
        p = np.asarray(pts, float)
        x0, y0 = np.clip(np.floor(p.min(0)).astype(int) - PAD, 0, None)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + PAD, [w - 1, h - 1])
        m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(m, [np.round(p - (x0, y0)).astype(np.int32)], 1)
        self.x0, self.y0, self.m = x0, y0, m.astype(bool)
        self.area = int(self.m.sum())

    @property
    def box(self):
        return self.x0, self.y0, self.x0 + self.m.shape[1], self.y0 + self.m.shape[0]

    def frac_in(self, excl: np.ndarray) -> float:
        return float((self.m & excl[self.y0:self.y0 + self.m.shape[0], self.x0:self.x0 + self.m.shape[1]]).sum()) / max(self.area, 1)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def pair(a: Shape, b: Shape):
    """a and b on their shared bounding box, or None when the boxes do not overlap."""
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    if min(ax1, bx1) <= max(ax0, bx0) or min(ay1, by1) <= max(ay0, by0):
        return None
    x0, y0, x1, y1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
    out = []
    for s in (a, b):
        c = np.zeros((y1 - y0, x1 - x0), bool)
        c[s.y0 - y0:s.y0 - y0 + s.m.shape[0], s.x0 - x0:s.x0 - x0 + s.m.shape[1]] = s.m
        out.append(c)
    return out


def iou(a: Shape, b: Shape) -> float:
    p = pair(a, b)
    return 0.0 if p is None else float((p[0] & p[1]).sum()) / float((p[0] | p[1]).sum())


def boundary_dist(a: Shape, b: Shape) -> float:
    ma, mb = (np.pad(m, 1) for m in pair(a, b))
    k = np.ones((3, 3), np.uint8)
    edge = [m & ~cv2.erode(m.astype(np.uint8), k).astype(bool) for m in (ma, mb)]
    d = [cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3) for e in edge]
    return float((d[1][edge[0]].mean() + d[0][edge[1]].mean()) / 2)


def match(labels: list[Shape], preds: list[Shape]) -> list[tuple[int, int, float]]:
    cand = sorted(((iou(l, p), i, j) for i, l in enumerate(labels) for j, p in enumerate(preds)), reverse=True)
    used_l, used_p, out = set(), set(), []
    for v, i, j in cand:
        if v < IOU:
            break
        if i not in used_l and j not in used_p:
            used_l.add(i); used_p.add(j); out.append((i, j, v))
    return out


def score(labels: list[tuple[str, Shape]], preds: list[Shape]) -> dict:
    """labels: (class, shape) already filtered; preds: shapes already filtered. Per-frame counts."""
    m = match([s for _, s in labels], preds)
    hit = {i for i, _, _ in m}
    return {"labels": labels, "hit": hit, "n_pred": len(preds), "matches": m, "preds": preds}


def frame_shapes(ann: dict, man: pd.Series):
    h, w = ann["imageHeight"], ann["imageWidth"]
    excl = np.zeros((h, w), bool)
    climber = [s for s in ann["shapes"] if s["label"] == "climber"]
    boxes = [np.asarray(s["points"], float) for s in climber] or [np.array([[man.climber_x0, man.climber_y0], [man.climber_x1, man.climber_y1]])]
    for b in boxes:
        x0, y0 = np.floor(b.min(0)).astype(int); x1, y1 = np.ceil(b.max(0)).astype(int)
        excl[max(y0, 0):y1, max(x0, 0):x1] = True
    for s in ann["shapes"]:
        if s["label"] == "ignore":
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(np.asarray(s["points"])).astype(np.int32)], 1)
            excl |= m.astype(bool)
    labels = [("volume" if s["label"] == "volume" else "hold", Shape(s["points"], h, w)) for s in ann["shapes"]
              if s["label"] in ("hold", "downhold", "volume") and len(s["points"]) >= 3]
    return h, w, excl, labels


def summarise(frames: dict) -> dict:
    """frames: video -> score() output. Pooled over frames."""
    areas = [s.area for f in frames.values() for c, s in f["labels"] if c == "hold"]
    small = np.quantile(areas, 1 / 3) if areas else 0
    tot = {"hold": [0, 0], "volume": [0, 0], "small": [0, 0]}
    tp = n_pred = 0
    ious, dists = [], []
    for f in frames.values():
        for i, (c, s) in enumerate(f["labels"]):
            keys = [c] + (["small"] if c == "hold" and s.area <= small else [])
            for k in keys:
                tot[k][0] += i in f["hit"]; tot[k][1] += 1
        tp += len(f["matches"]); n_pred += f["n_pred"]
        for i, j, v in f["matches"]:
            ious.append(v); dists.append(boundary_dist(f["labels"][i][1], f["preds"][j]))
    r = {f"{k}_R": a / b if b else np.nan for k, (a, b) in tot.items()}
    return r | {"P": tp / n_pred if n_pred else np.nan, "n_hold": tot["hold"][1], "n_vol": tot["volume"][1],
                "n_pred": n_pred, "small_px": small, "IoU": np.mean(ious) if ious else np.nan,
                "bdist_px": np.median(dists) if dists else np.nan}


def evaluate(labels_dir: Path, manifest: pd.DataFrame, preds_of) -> tuple[dict, dict]:
    """preds_of(video, h, w) -> (list of point lists, box_only). Returns (pooled summary, per-frame recall)."""
    frames, per = {}, {}
    for jp in sorted(labels_dir.glob("*.json")):
        ann = json.loads(jp.read_text(encoding="utf-8"))
        h, w, excl, labels = frame_shapes(ann, manifest.loc[jp.stem])
        polys, box_only = preds_of(jp.stem, h, w)
        preds = [s for s in (Shape(p, h, w) for p in polys if len(p) >= 3) if s.frac_in(excl) <= 0.5]
        labels = [(c, s) for c, s in labels if s.frac_in(excl) <= 0.5]
        if box_only:
            labels = [(c, Shape(rect(*s.box), h, w)) for c, s in labels]
        frames[jp.stem] = score(labels, preds)
        one = summarise({jp.stem: frames[jp.stem]})
        per[jp.stem] = f"{one['hold_R']:.2f} / {one['P']:.2f} ({one['n_hold'] + one['n_vol']} labels, {one['n_pred']} preds)"
    return summarise(frames), per


def demo() -> None:
    h = w = 100
    labs = [("hold", Shape(rect(10, 10, 30, 30), h, w)), ("hold", Shape(rect(50, 50, 60, 60), h, w))]
    f = {"a": score(labs, [Shape(rect(10, 10, 30, 30), h, w), Shape(rect(80, 80, 90, 90), h, w)])}
    s = summarise(f)
    assert s["hold_R"] == 0.5 and s["P"] == 0.5 and s["IoU"] == 1.0 and s["bdist_px"] == 0.0, s
    shifted = Shape(rect(12, 10, 32, 30), h, w)
    assert 0.5 < iou(labs[0][1], shifted) < 1 and 0.8 <= boundary_dist(labs[0][1], shifted) <= 1.2  # 2 px shift: half the edges 2 px off
    print("demo ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/processed/_holdeval"))
    ap.add_argument("--labels", type=Path, help="label folder (default <root>/labels)")
    ap.add_argument("--model", action="append", default=[], help="name=weights.pt (YOLO seg, run on <root>/frames)")
    ap.add_argument("--boxes", action="append", default=[], help="name=folder of <video>.csv boxes (x0,y0,x1,y1)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--device", default="0")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    man = pd.read_csv(a.root / "manifest.csv").set_index("video")
    labels = a.labels or a.root / "labels"
    rows, per = {}, {}
    for spec in a.boxes:
        name, d = spec.split("=", 1)
        rows[name], per[name] = evaluate(labels, man, lambda v, h, w: (
            [rect(*r) for r in pd.read_csv(Path(d) / f"{v}.csv")[["x0", "y0", "x1", "y1"]].to_numpy()], True))
    for spec in a.model:
        name, wts = spec.split("=", 1)
        from ultralytics import YOLO
        model = YOLO(wts)
        def preds(v, h, w):
            r = model.predict(str(a.root / "frames" / f"{v}.jpg"), conf=a.conf, imgsz=a.imgsz, device=a.device, retina_masks=True, verbose=False)[0]
            from holdft_kit import mask_polygons  # largest piece; masks.xy zigzags across split masks
            return [p for p in mask_polygons(r) if p is not None], False
        rows[name], per[name] = evaluate(labels, man, preds)
    print(f"{len(per[next(iter(per))])} labelled frames; match = IoU >= {IOU}; small = smallest third of hold labels by area")
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("\nper frame: hold recall / precision")
    print(pd.DataFrame(per).to_string())


if __name__ == "__main__":
    main()
