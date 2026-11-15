"""Draw planned routes next to the observed climb on a frame of the video (route_feet.py --save-plans output).

Per video one image: a panel per plan (--plans-to-draw) and the observed move sequence, all on the same frame (the
first frame inside the labelled segments, camera assumed static). Route holds thin grey, holds a hand / foot was seen
on thin green, start holds as limb-coloured squares, the top hold yellow. Each move is an arrow from the limb's
previous hold to the new one with its step number, LH red, RH blue, LF orange, RF purple.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

from climbexp.config import ROOT, load_config
from climbexp.io_video import frames_at

COLOUR = {"LH": (40, 40, 230), "RH": (230, 120, 30), "LF": (0, 150, 255), "RF": (200, 60, 170)}  # BGR
LIMBS = ["LH", "RH", "LF", "RF"]
HEIGHT = 900


def outline(img, h: dict, colour, width: int) -> None:
    poly = h.get("polygon_px") or [[h["bbox_px"][0], h["bbox_px"][1]], [h["bbox_px"][2], h["bbox_px"][1]],
                                   [h["bbox_px"][2], h["bbox_px"][3]], [h["bbox_px"][0], h["bbox_px"][3]]]
    cv2.polylines(img, [np.array(poly, np.int32)], True, colour, width, cv2.LINE_AA)


def text(img, s: str, xy, scale: float, colour=(255, 255, 255)) -> None:
    xy = tuple(int(v) for v in xy)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(2, int(4 * scale)), cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, max(1, int(2 * scale)), cv2.LINE_AA)


def panel(frame, holds: dict, item: dict, seq: list, title: str, labels: bool = True) -> np.ndarray:
    img = (frame * 0.55).astype(np.uint8)
    unit = max(img.shape[:2]) / 1000  # line and font scale
    for h in item["route"]:
        outline(img, holds[h], (150, 150, 150), max(1, int(unit)))
    for h in set(item["seen_hand"]) | set(item["seen_foot"]):
        if h in holds:
            outline(img, holds[h], (80, 200, 80), max(1, int(1.5 * unit)))
    outline(img, holds[item["top"]], (0, 230, 255), max(2, int(4 * unit)))
    c = {h: np.array(holds[h]["center_px"], float) for h in holds}
    if labels:
        text(img, "TOP", c[item["top"]] + (-20 * unit, -25 * unit), 0.9 * unit, (0, 230, 255))
    now = dict(zip(LIMBS, item["start"]))
    for l, h in now.items():
        if h is not None and h in c:
            p = c[h].astype(int)
            r = int(12 * unit)
            cv2.rectangle(img, tuple(p - r), tuple(p + r), COLOUR[l], max(2, int(3 * unit)))
            if labels:
                text(img, "S", p + (-6 * unit, 6 * unit), 0.6 * unit, COLOUR[l])
    for i, (l, h) in enumerate(seq, 1):
        if h not in c:
            continue
        q = c[h]
        if now.get(l) is not None and now[l] in c:
            cv2.arrowedLine(img, tuple(c[now[l]].astype(int)), tuple(q.astype(int)), COLOUR[l], max(2, int(3 * unit)),
                            cv2.LINE_AA, tipLength=0.08)
        cv2.circle(img, tuple(q.astype(int)), int(11 * unit), COLOUR[l], -1, cv2.LINE_AA)
        text(img, str(i), q + (-7 * unit, 6 * unit), 0.55 * unit)
        now[l] = h
    n_feet = sum(l in ("LF", "RF") for l, _ in seq)
    if labels:
        text(img, f"{title}: {len(seq)} moves ({n_feet} feet)", (20 * unit, 45 * unit), 1.1 * unit)
    s = HEIGHT / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * s), HEIGHT), interpolation=cv2.INTER_AREA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--plans", type=Path, required=True)
    ap.add_argument("--plans-to-draw", default="B,A-rule")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-text", action="store_true", help="no English labels (title, TOP, S), for slides that caption it")
    ap.add_argument("--separate", action="store_true", help="one image per panel (<video>_<plan>.jpg) instead of side by side")
    a = ap.parse_args()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    a.out.mkdir(parents=True, exist_ok=True)
    for v, item in json.loads(a.plans.read_text(encoding="utf-8")).items():
        b = out_dir / v
        meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
        holds = {h["hold_id"]: h for h in json.loads((b / "holds.json").read_text(encoding="utf-8"))}
        frame = frames_at(meta["source_path"], [float(item.get("t_ms", 0.0))])[0]
        names = [p for p in a.plans_to_draw.split(",") if p in item["plans"]] + ["observed"]
        panels = [panel(frame, holds, item, item["plans"][p] if p != "observed" else [tuple(x) for x in item["observed"]], p,
                        not a.no_text) for p in names]
        if a.separate:
            for p, im in zip(names, panels):
                cv2.imwrite(str(a.out / f"{v}_{p}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        else:
            cv2.imwrite(str(a.out / f"{v}.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(v, len(panels), "panels", flush=True)


if __name__ == "__main__":
    main()
