"""One frame through the pipeline, for slides (11/12): raw, pose, holds, contacts as four images.

raw.jpg the frame; pose.jpg the skeleton (bones white, joints cyan); holds.jpg every hold outline (route_plan.carried
volumes blue); contact.jpg the four holds the limbs are on, filled in the limb's colour (LH red, RH blue, LF orange,
RF purple), with a line from the hand / foot point. Static cameras only (holds are in frame-0 px).
Default frame: the middle one of the frames with all four limbs on holds.
Usage (server): python scripts/frame_viz.py --config <root>/config.yaml --video <id> --out dir [--frame N]
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.config import load_config
from climbexp.io_video import frames_at
from route_plan import carried

BONES = [("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"), ("left_shoulder", "left_hip"),
         ("right_shoulder", "right_hip"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
         ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_hip", "left_knee"),
         ("left_knee", "left_ankle"), ("left_ankle", "left_foot_index"), ("right_hip", "right_knee"),
         ("right_knee", "right_ankle"), ("right_ankle", "right_foot_index"), ("left_wrist", "left_index"),
         ("right_wrist", "right_index")]
LIMB = {"LH": ("left_index", (60, 60, 235)), "RH": ("right_index", (235, 140, 40)),
        "LF": ("left_foot_index", (0, 160, 255)), "RF": ("right_foot_index", (210, 70, 180))}  # BGR


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame", type=int)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1600)
    a = ap.parse_args()
    b = Path(load_config(a.config)["paths"]["output_dir"]) / a.video
    meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
    sk = pd.read_parquet(b / "skeleton.parquet", columns=["frame_idx", "timestamp_ms", "landmark_name", "x_px", "y_px"])
    c = pd.read_parquet(b / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
    c = c.assign(h=c.hold_id.where(c.inferred_hold.isna(), c.inferred_hold))
    on = c.pivot(index="frame_idx", columns="limb", values="h").reindex(columns=list(LIMB))
    hs = json.loads((b / "holds.json").read_text(encoding="utf-8"))
    hv = {h["hold_id"]: h for h in hs if h.get("polygon_px")}
    full = on.index[on.isin(list(hv)).all(1)]  # 'unknown' / 'none' are strings, not holds
    f = a.frame if a.frame is not None else int(full[len(full) // 2])
    vols = set(carried(hs))
    pts = sk[sk.frame_idx == f].set_index("landmark_name")[["x_px", "y_px"]]
    img = frames_at(meta["source_path"], [float(sk[sk.frame_idx == f].timestamp_ms.iloc[0])])[0]
    th = max(2, img.shape[0] // 300)
    poly = lambda h: np.round(np.asarray(hv[h]["polygon_px"])).astype(np.int32)
    a.out.mkdir(parents=True, exist_ok=True)
    save = lambda name, im: cv2.imwrite(str(a.out / name), cv2.resize(im, (a.width, int(im.shape[0] * a.width / im.shape[1])),
                                                                      interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])

    def skeleton(im, colour=(245, 245, 245), joints=(240, 200, 60), w=th):
        for p, q in BONES:
            if p in pts.index and q in pts.index:
                cv2.line(im, tuple(pts.loc[p].astype(int)), tuple(pts.loc[q].astype(int)), colour, w, cv2.LINE_AA)
        for _, r in pts.iterrows():
            cv2.circle(im, (int(r.x_px), int(r.y_px)), w + 2, joints, -1, cv2.LINE_AA)

    save("raw.jpg", img)
    pose = (img * 0.6).astype(np.uint8)
    skeleton(pose)
    save("pose.jpg", pose)
    holds = (img * 0.45).astype(np.uint8)
    for h in hv:
        cv2.polylines(holds, [poly(h)], True, (255, 140, 40) if h in vols else (80, 230, 255), th if h in vols else max(1, th // 2 + 1), cv2.LINE_AA)
    save("holds.jpg", holds)
    con = (img * 0.45).astype(np.uint8)
    fill = con.copy()
    for l, (pt, col) in LIMB.items():
        h = on.loc[f, l]
        if h in hv:
            cv2.fillPoly(fill, [poly(h)], col)
    con = cv2.addWeighted(fill, 0.55, con, 0.45, 0)
    skeleton(con, (200, 200, 200), (200, 200, 200), max(1, th - 1))
    for l, (pt, col) in LIMB.items():
        h = on.loc[f, l]
        if h in hv:
            cv2.polylines(con, [poly(h)], True, col, th, cv2.LINE_AA)
            if pt in pts.index:
                cv2.circle(con, tuple(pts.loc[pt].astype(int)), th * 3, col, -1, cv2.LINE_AA)
    save("contact.jpg", con)
    print(a.video, "frame", f, {l: on.loc[f, l] for l in LIMB}, "volumes", len(vols))


if __name__ == "__main__":
    main()
