"""Prepare the route-hold click tool for the fixed test videos.

For each video in test_videos.txt: a clean wall image = per-pixel median of its viz frames (the climber and the
overlay move, the wall does not), and hint points = every clicked limb point with contact H in that video
(holds someone actually used). Points are normalized image coords (0-1).

Usage: python -I holdclick_prep.py <viz zip> <run dir with moves.npz, test_videos.txt, out/*.npz> <holdclick dir>
"""
import sys, json, zipfile, pathlib, numpy as np, cv2

ZIP, RUN, OUT = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]); OUT.mkdir(exist_ok=True)
z = zipfile.ZipFile(ZIP); names = z.namelist()
d = np.load(RUN / "moves.npz"); vid = np.array([r.split("_m")[0] for r in d["row_id"]])
meta = {}
for v in (RUN / "test_videos.txt").read_text().split():
    ims = [cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 1) for n in names if n.startswith(f"viz/{v}_")]
    cv2.imwrite(str(OUT / f"{v}.jpg"), np.median(np.stack(ims), 0).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    H, W = np.load(RUN / "out" / f"{v}.npz")["hw"]; rows = np.where(vid == v)[0]; pts = []
    for side, ct in (("click_a", "ct_a"), ("click_b", "ct_b")):
        p = d[side][rows] * d["arm_px"][rows, None, None] + d["com_a_px"][rows, None, :]
        for i, j in zip(*np.where((d[ct][rows] == 0) & ~np.isnan(d[side][rows][..., 0]))):
            q = p[i, j] / [W, H]
            if all(np.hypot(*(q - np.array(o))) > 0.015 for o in pts): pts.append([round(float(q[0]), 4), round(float(q[1]), 4)])
    meta[v] = {"img": f"{v}.jpg", "frames": len(ims), "hints": pts}
    print(v, len(ims), "frames,", len(pts), "hint holds")
(OUT / "videos.json").write_text(json.dumps(meta), encoding="utf-8")
