"""Draw the volumes (route_plan.carried: outlines carrying other holds) on the first frame, for a look by eye (11/12).

Wall dimmed, holds thin grey, volumes filled blue and outlined, the holds on them green, outlines over 1% of the
frame that carry nothing (the old size rule's volumes, holds_reseg --volume-area) magenta. Each volume is labelled
with its frame share, the frames a hand / foot was on it and the holds on it.
Videos: --videos, or the ones with volumes sorted by how many, taken evenly from few to many.
Usage (server): python scripts/volume_viz.py --config <root>/config.yaml --n 12 --out dir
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
from route_plan import volumes_of


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--height", type=int, default=1400)
    ap.add_argument("--videos", nargs="*", help="these videos instead")
    a = ap.parse_args()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    found = []
    for b in sorted(p for p in out_dir.iterdir() if (p / "meta.json").exists() and (p / "holds.json").exists()):
        hs = json.loads((b / "holds.json").read_text(encoding="utf-8"))
        if a.videos and b.name not in a.videos:
            continue
        on = volumes_of(b)
        if on or a.videos:
            found.append((len(on), b, hs, on))
    found.sort(key=lambda x: x[0])
    print(f"{len(found)} videos with volumes, {sum(f[0] for f in found)} volumes")
    a.out.mkdir(parents=True, exist_ok=True)
    pick = range(len(found)) if a.videos else np.unique(np.linspace(0, len(found) - 1, a.n).round().astype(int))
    for i in pick:
        nv, b, hs, on = found[i]
        meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
        h, w = int(meta["height"]), int(meta["width"])
        t0 = pd.read_parquet(b / "skeleton.parquet", columns=["timestamp_ms"]).timestamp_ms.min()
        img = frames_at(meta["source_path"], [float(t0)])
        img = img[0] if img and img[0].shape[:2] == (h, w) else np.zeros((h, w, 3), np.uint8)
        c = pd.read_parquet(b / "experiments/contacts/contacts.parquet", columns=["limb", "hold_id", "inferred_hold"])
        c = c.assign(hh=c.hold_id.where(c.inferred_hold.isna(), c.inferred_hold)).dropna(subset=["hh"])
        th = max(2, h // 600)
        base = (img * 0.6).astype(np.uint8)
        fill = base.copy()
        vols = [hd for hd in hs if hd["hold_id"] in on]
        carry = set().union(*on.values()) if on else set()
        for hd in hs:
            if hd["hold_id"] not in on and hd.get("polygon_px"):
                p = np.round(np.asarray(hd["polygon_px"])).astype(np.int32)
                big = cv2.contourArea(p.astype(np.float32)) > 0.01 * h * w
                cv2.polylines(base, [p], True, (0, 220, 0) if hd["hold_id"] in carry else (255, 0, 255) if big else (170, 170, 170),
                              th if hd["hold_id"] in carry or big else 1)
        for v in vols:
            cv2.fillPoly(fill, [np.round(np.asarray(v["polygon_px"])).astype(np.int32)], (255, 120, 0))
        base = cv2.addWeighted(fill, 0.35, base, 0.65, 0)
        for v in vols:
            p = np.round(np.asarray(v["polygon_px"])).astype(np.int32)
            share = cv2.contourArea(p.astype(np.float32)) / (h * w)
            cv2.polylines(base, [p], True, (255, 120, 0), th * 2)
            g = c[c.hh == v["hold_id"]]
            txt = f"{share:.1%} H{g.limb.isin(['LH', 'RH']).sum()} F{g.limb.isin(['LF', 'RF']).sum()} on{len(on.get(v['hold_id'], ()))}"
            x, y = np.round(p.mean(0)).astype(int)
            for col, t in (((255, 255, 255), th * 3), ((0, 0, 0), th)):
                cv2.putText(base, txt, (int(x) - 60, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, col, t)
        s = a.height / h
        img = cv2.resize(base, (int(w * s), a.height), interpolation=cv2.INTER_AREA)
        head = f"{b.name} {w}x{h} | volumes {nv} of {len(hs)} | contact frames on volumes: hands {c[c.hh.isin({v['hold_id'] for v in vols}) & c.limb.isin(['LH', 'RH'])].shape[0]}, feet {c[c.hh.isin({v['hold_id'] for v in vols}) & c.limb.isin(['LF', 'RF'])].shape[0]}"
        strip = np.full((50, img.shape[1], 3), 255, np.uint8)
        cv2.putText(strip, head, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imwrite(str(a.out / f"{b.name}.jpg"), np.vstack([strip, img]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(head, flush=True)


if __name__ == "__main__":
    main()
