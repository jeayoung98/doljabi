"""Draw why a video's route colour goes wrong (11/12): videos whose start and top hold colours disagree.

Three panels per video, all in the reference frame (registered cameras resampled into it):
  1. the first frame with both hands on the start holds: start holds cyan, the hand points (wrist, index) red;
  2. the first frame with a hand on the top hold: top hold magenta;
  3. the wall darkened, every hold filled with its colour reading (--lab), the route (route_plan.route_holds) outlined
     white, the holds the hands stayed on marked with a dot: green on the route, red off it; start / top outlined as above.
A strip on top: the start and top colour swatches and their CIELab chroma / hue.
Usage (server): python scripts/route_colour_viz.py --config <root>/config.yaml --labels lab_labels.csv --lab hold_lab_robust.json --n 8 --out dir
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
from nextmove_goal import cielab, hand_samples, read_labels, same_colour
from route_feet import Wall, observed, segments_of
from route_plan import route_holds, volumes_of

HANDPTS = ("left_wrist", "right_wrist", "left_index", "right_index")


def bgr(lab8) -> tuple:
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[np.clip(lab8, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0])


def poly(hd) -> np.ndarray:
    x0, y0, x1, y1 = hd["bbox_px"]
    return np.round(np.asarray(hd["polygon_px"] or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])).astype(np.int32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--lab", default="hold_lab_robust.json")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--height", type=int, default=1400)
    a = ap.parse_args()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    _, holds, _, _, tops = hand_samples(out_dir, labels)
    lab = json.loads((out_dir / "_nextmove" / a.lab).read_text(encoding="utf-8"))
    bad = []
    for v, (top, _) in sorted(tops.items()):
        segs = segments_of(out_dir, v, labels) if v in holds else []
        if not len(segs):
            continue
        w = Wall(holds[v], {})
        start, seen, _ = observed(out_dir, v, w, segs)
        if start is None:
            continue
        st = (w.ids[start[0]], w.ids[start[1]])
        col = lab.get(v, {})
        ref = [col[h] for h in (*st, top) if h in col]
        if not all(same_colour(r, o) for i, r in enumerate(ref) for o in ref[i + 1:]):
            bad.append((v, st, top, seen["hand"], segs))
    print(f"{len(bad)} videos with start/top colours that disagree; drawing {min(a.n, len(bad))}")
    a.out.mkdir(parents=True, exist_ok=True)
    pick = [bad[i] for i in np.unique(np.linspace(0, len(bad) - 1, a.n).round().astype(int))] if bad else []
    for v, st, top, hand, segs in pick:
        b = out_dir / v
        meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
        h, wd = int(meta["height"]), int(meta["width"])
        hv = {hd["hold_id"]: hd for hd in json.loads((b / "holds.json").read_text(encoding="utf-8"))}
        col = lab.get(v, {})
        route = set(route_holds(holds[v], col, st, top, volumes=volumes_of(b)))
        reg = meta["camera_motion"] == "registered" and (b / "camera.parquet").exists()
        H = homography_lookup(applied_homographies(pd.read_parquet(b / "camera.parquet"), meta["camera_motion"])) if reg else None
        sk = pd.read_parquet(b / "skeleton.parquet", columns=["frame_idx", "timestamp_ms", "landmark_name", "x_px", "y_px"])
        t_of = sk.groupby("frame_idx").timestamp_ms.first()
        c = pd.read_parquet(b / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
        c = c.assign(hh=c.hold_id.where(c.inferred_hold.isna(), c.inferred_hold))
        f = c.frame_idx.to_numpy()[:, None]
        c = c[((f >= segs[:, 0]) & (f <= segs[:, 1])).any(1)]
        piv = c.pivot(index="frame_idx", columns="limb", values="hh")
        f_start = piv.index[(piv.get("LH") == st[0]) & (piv.get("RH") == st[1])]
        f_top = piv.index[(piv.get("LH") == top) | (piv.get("RH") == top)]
        frames = [int(f_start[0]) if len(f_start) else int(segs[0, 0]), int(f_top[0]) if len(f_top) else int(segs[-1, 1])]
        th = max(3, h // 500)
        panels = []
        for fi, focus, colr in ((frames[0], st, (255, 255, 0)), (frames[1], (top,), (255, 0, 255))):
            fi = int(t_of.index[np.abs(t_of.index - fi).argmin()])
            img = frames_at(meta["source_path"], [float(t_of[fi])])
            img = img[0] if img and img[0].shape[:2] == (h, wd) else np.zeros((h, wd, 3), np.uint8)
            if reg:
                img = into_reference(img, H(fi))
            for hid in focus:
                if hid in hv:
                    cv2.polylines(img, [poly(hv[hid])], True, colr, th * 2)
            for _, p in sk[(sk.frame_idx == fi) & sk.landmark_name.isin(HANDPTS)].iterrows():
                cv2.circle(img, (int(p.x_px), int(p.y_px)), th * 3, (0, 0, 255), -1)
            panels.append(img)
        base = frames_at(meta["source_path"], [float(t_of.iloc[0])])
        m3 = (base[0] if base and base[0].shape[:2] == (h, wd) else np.zeros((h, wd, 3), np.uint8)) * 0.3
        m3 = m3.astype(np.uint8)
        for hid, hd in hv.items():
            if hid in col:
                cv2.fillPoly(m3, [poly(hd)], bgr(col[hid]))
            cv2.polylines(m3, [poly(hd)], True, (255, 255, 255) if hid in route else (60, 60, 60), th if hid in route else 1)
        for hid in st:
            cv2.polylines(m3, [poly(hv[hid])], True, (255, 255, 0), th * 2)
        cv2.polylines(m3, [poly(hv[top])], True, (255, 0, 255), th * 2)
        for hid in hand - set(st) - {top}:
            if hid in hv:
                cx, cy = poly(hv[hid]).mean(0).astype(int)
                cv2.circle(m3, (int(cx), int(cy)), th * 4, (0, 200, 0) if hid in route else (0, 0, 255), -1)
                cv2.circle(m3, (int(cx), int(cy)), th * 4, (0, 0, 0), 2)
        panels.append(m3)
        s = a.height / h
        row = np.hstack([cv2.resize(p, (int(wd * s), a.height), interpolation=cv2.INTER_AREA) for p in panels])
        strip = np.full((90, row.shape[1], 3), 255, np.uint8)
        x = 10
        for name, hid in (("start L", st[0]), ("start R", st[1]), ("top", top)):
            cv2.rectangle(strip, (x, 10), (x + 60, 70), bgr(col[hid]) if hid in col else (127, 127, 127), -1)
            cv2.rectangle(strip, (x, 10), (x + 60, 70), (0, 0, 0), 1)
            cl = cielab(col[hid]) if hid in col else np.zeros(3)
            txt = f"{name} {hid}: C {np.hypot(*cl[1:]):.0f} h {np.degrees(np.arctan2(cl[2], cl[1])) % 360:.0f}"
            cv2.putText(strip, txt, (x + 70, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            x += 480
        on = len((hand - set(st) - {top}) & route); n = len(hand - set(st) - {top})
        cv2.putText(strip, f"{v} | hand holds on route {on}/{n} | route {len(route)}/{len(hv)} holds | frames {frames}",
                    (x, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.imwrite(str(a.out / f"{v}.jpg"), np.vstack([strip, row]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(v, st, top, f"on route {on}/{n}", flush=True)


if __name__ == "__main__":
    main()
