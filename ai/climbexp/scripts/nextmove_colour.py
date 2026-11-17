"""Mean CIE Lab colour of every hold, for the hold model's route-colour features (nextmove_holdmodel.py --colour).

Static cameras: from the frame SAM took the hold's mask from (the climber does not hide it), as nextmove_encoders.py
does, and holds already in its encoders.npz are copied instead of decoded again. Registered cameras: from frame 0,
whose pixels the holds were moved into (the mask frame's own pixels do not line up with the stored outline).
Output _nextmove/hold_lab.json: video -> hold id -> [L, a, b] (OpenCV 8-bit Lab); holds with an empty mask left out.

Default since 11/12 (--first-frame for the old reading): the fine-tuned hold files carry no mask frame, so the default read every hold from the first frame,
where the climber stands on the start holds (start holds came out grey). Instead: --frames frames spread over the video
(registered cameras resampled into the reference frame), each hold's outline eroded by ERODE of its smaller side (the
outline's edge pixels are wall), pixels inside the climber's skeleton box (+ PERSON_PAD) or outside the warped image
left out, the per-channel median per frame where at least half the hold is visible, then the median over those frames.
A hold never half visible falls back to all its frames.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.camera import applied_homographies, homography_lookup, into_reference
from climbexp.config import ROOT, load_config
from climbexp.io_video import frames_at

ERODE, PERSON_PAD, MIN_PX, HIGHLIGHT = 0.15, 0.1, 20, 0.8


def hold_pixels(holds: list, h: int, w: int) -> list:
    """(hold id, ys, xs) of each hold's eroded outline (the whole outline when erosion leaves under MIN_PX)."""
    out = []
    for hd in holds:
        x0, y0, x1, y1 = hd["bbox_px"]
        poly = np.asarray(hd["polygon_px"] or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        bx0, by0 = np.maximum(np.floor(poly.min(0)).astype(int), 0)
        bx1, by1 = np.minimum(np.ceil(poly.max(0)).astype(int), [w - 1, h - 1])
        if bx1 <= bx0 or by1 <= by0:
            continue
        m = np.zeros((by1 - by0 + 1, bx1 - bx0 + 1), np.uint8)
        cv2.fillPoly(m, [np.round(poly - (bx0, by0)).astype(np.int32)], 1)
        e = max(1, int(ERODE * min(m.shape)))
        me = cv2.erode(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
        ys, xs = np.nonzero(me if me.sum() >= MIN_PX else m)
        if len(ys):
            out.append((hd["hold_id"], ys + by0, xs + bx0))
    return out


def frame_colours(lab: np.ndarray, px: list, person, valid) -> dict:
    """hold id -> (median Lab of its visible pixels or None, median Lab of all its pixels) in one frame.
    person: (x0, y0, x1, y1) or None; valid: bool image (warped-in pixels) or None."""
    out = {}
    for hid, ys, xs in px:
        ok = np.ones(len(ys), bool)
        if person is not None:
            ok &= ~((xs >= person[0]) & (xs <= person[2]) & (ys >= person[1]) & (ys <= person[3]))
        if valid is not None:
            ok &= valid[ys, xs]
        v = lab[ys, xs].astype(float)
        out[hid] = (body(v[ok]) if ok.sum() >= max(MIN_PX // 2, len(ys) // 2) else None, body(v))
    return out


def body(v: np.ndarray) -> np.ndarray:
    """The hold's own colour from its Lab pixels: specular highlights and chalk are lighter and greyer than the plastic
    (a lit red reads salmon, 11/12 user), so only pixels at or above the median chroma and at or below the HIGHLIGHT
    lightness quantile count; their median. Grey, white and black holds lose little (their chroma is low throughout)."""
    if len(v) < MIN_PX:
        return np.median(v, 0)
    c = np.hypot(v[:, 1] - 128, v[:, 2] - 128)
    keep = (c >= np.median(c)) & (v[:, 0] <= np.quantile(v[:, 0], HIGHLIGHT))
    return np.median(v[keep] if keep.sum() >= MIN_PX // 2 else v, 0)


def hold_lab_robust(bundle: Path, path: str, n_frames: int) -> dict:
    meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
    h, w = int(meta["height"]), int(meta["width"])
    holds = json.loads((bundle / "holds.json").read_text(encoding="utf-8"))
    sk = pd.read_parquet(bundle / "skeleton.parquet", columns=["frame_idx", "timestamp_ms", "x_px", "y_px", "visibility"])
    cam_file = bundle / "camera.parquet"
    reg = meta["camera_motion"] == "registered" and cam_file.exists()
    H = homography_lookup(applied_homographies(pd.read_parquet(cam_file), meta["camera_motion"])) if reg else None
    t_of = sk.groupby("frame_idx").timestamp_ms.first()
    pick = t_of.index[np.unique(np.linspace(0, len(t_of) - 1, n_frames).round().astype(int))]
    px = hold_pixels(holds, h, w)
    seen, every = {}, {}
    for f in pick:
        img = frames_at(path, [float(t_of[f])])
        if not img or img[0].shape[:2] != (h, w):
            continue
        img, valid = img[0], None
        if reg:
            img = into_reference(img, H(f))
            valid = into_reference(np.full((h, w), 255, np.uint8), H(f)) > 0
        p = sk[(sk.frame_idx == f) & (sk.visibility > 0.3)]
        person = None
        if len(p):
            x0, y0, x1, y1 = p.x_px.min(), p.y_px.min(), p.x_px.max(), p.y_px.max()
            pad = PERSON_PAD * max(x1 - x0, y1 - y0)
            person = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        for hid, (vis, allpx) in frame_colours(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), px, person, valid).items():
            every.setdefault(hid, []).append(allpx)
            if vis is not None:
                seen.setdefault(hid, []).append(vis)
    return {hid: np.median(seen.get(hid) or every[hid], 0).round(2).tolist() for hid in every}


def demo() -> None:
    """A red hold with a white chalk patch and a wall-coloured rim; the climber covers it in one of three frames."""
    h = w = 60
    holds = [{"hold_id": "H", "bbox_px": [10, 10, 49, 49], "polygon_px": [[10, 10], [49, 10], [49, 49], [10, 49]]}]
    px = hold_pixels(holds, h, w)
    red, wall, chalk, skin = (120, 190, 170), (200, 128, 128), (250, 128, 128), (160, 140, 150)
    img = np.zeros((h, w, 3), np.uint8); img[:] = wall
    img[13:47, 13:47] = red; img[20:26, 20:26] = chalk  # rim of wall inside the outline, small chalk patch
    cov = img.copy(); cov[:, :] = skin
    frames = [frame_colours(img, px, None, None), frame_colours(cov, px, (0, 0, 59, 59), None), frame_colours(img, px, None, None)]
    vis = [f["H"][0] for f in frames if f["H"][0] is not None]
    assert len(vis) == 2 and np.allclose(np.median(vis, 0), red), vis
    lit = img.copy(); lit[13:47, 13:25] = (190, 165, 150)  # a third of the red under a highlight: lighter, greyer
    # ponytail: works while highlights + chalk cover under half the hold; a hold lit over most of its face stays pale
    got = frame_colours(lit, px, None, None)["H"][0]
    assert np.allclose(got, red), got
    print("demo ok")


def hold_lab(bundle: Path, path: str, frame0: bool) -> dict:
    """hold id -> mean Lab inside its polygon (box if no SAM outline)."""
    holds = json.loads((bundle / "holds.json").read_text(encoding="utf-8"))
    sk = pd.read_parquet(bundle / "skeleton.parquet", columns=["frame_idx", "timestamp_ms"]).drop_duplicates("frame_idx")
    t_of = dict(zip(sk.frame_idx, sk.timestamp_ms))
    idx = [] if frame0 else sorted({h["mask_frame_idx"] for h in holds if h.get("mask_frame_idx") is not None})
    imgs = dict(zip(idx, frames_at(path, [t_of[i] for i in idx])))
    first = frames_at(path, [float(sk.timestamp_ms.iloc[0])])[0]
    out = {}
    for h in holds:
        img = imgs.get(h.get("mask_frame_idx"), first)
        x0, y0, x1, y1 = h["bbox_px"]
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(h["polygon_px"] or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).astype(np.int32)], 1)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[mask > 0]
        if len(lab):
            out[h["hold_id"]] = lab.mean(0).round(2).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--first-frame", action="store_true", help="the reading before 11/12: mean over the whole outline in "
                    "the mask frame (frame 0 when the hold file has none); the default is the multi-frame body colour (--robust)")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="hold_lab.json", help="file name under _nextmove/")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    videos = sorted(set(np.load(root / "_nextmove/samples.npz")["video"]))
    out = {}
    enc = root / "_nextmove/encoders.npz"
    if not a.first_frame:
        src = {v: json.loads((root / v / "meta.json").read_text(encoding="utf-8"))["source_path"] for v in videos}
        with ProcessPoolExecutor(a.workers) as ex:
            for v, r in zip(videos, ex.map(hold_lab_robust, [root / v for v in videos], [src[v] for v in videos], [a.frames] * len(videos))):
                out[v] = r
                print(f"{v}: {len(r)} holds", flush=True)
    elif enc.exists():
        e = np.load(enc)
        for v, h, lab in zip(e["hold_video"], e["hold_id"], e["lab"]):
            if np.isfinite(lab).all():
                out.setdefault(str(v), {})[str(h)] = np.round(lab.astype(float), 2).tolist()
    for v in videos:
        meta = json.loads((root / v / "meta.json").read_text(encoding="utf-8"))
        if v not in out:
            out[v] = hold_lab(root / v, meta["source_path"], meta["camera_motion"] == "registered")
            print(f"{v}: {len(out[v])} holds ({meta['camera_motion']})", flush=True)
    out = {v: out[v] for v in videos}
    (root / "_nextmove" / a.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(out)} videos, {sum(map(len, out.values()))} holds")


if __name__ == "__main__":
    main()
