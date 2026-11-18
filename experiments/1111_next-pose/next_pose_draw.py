"""Draw test rows of next_pose.py: stance A (grey), real stance B (green), predicted B (red), limb ends of B (11/11).
Input (in run/): next_pose_pred.npz (next_pose.py) or, with PRED=tf_pose_pred.npz, the file tf_pose.py writes.
Usage (from run/, R = <repo>, needs cv2): [PRED=tf_pose_pred.npz] python $R/experiments/1111_next-pose/next_pose_draw.py  -> run/next_pose/sheet.jpg
"""
import os, pathlib, numpy as np, cv2

EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (9, 23), (10, 24), (15, 17), (16, 20), (0, 5), (0, 6)]
S, W, N, COLS = 110, 520, 12, 4                       # px per arm, panel size, panels, columns
PRED = os.environ.get("PRED", "next_pose_pred.npz"); OUT = "next_pose/sheet.jpg" if PRED == "next_pose_pred.npz" else f"next_pose/sheet_{pathlib.Path(PRED).stem}.jpg"   # PRED=tf_pose_pred.npz: the merged transformer, same 12 rows
d = np.load(PRED); rng = np.random.default_rng(0)
pick = rng.choice(np.where((d["err_copy"] > 0.3) & (d["err_copy"] < 1.0))[0], N, replace=False)
sheet = np.full((W * (N // COLS), W * COLS, 3), 255, np.uint8)
for n, i in enumerate(pick):
    im = np.full((W, W, 3), 255, np.uint8); c = np.nanmean(d["B"][i][:, :2], 0); px = lambda p: tuple(int(v) for v in (np.asarray(p) - c) * S + W / 2)
    for J, col, th, seen in ((d["A"][i], (190, 190, 190), 2, d["A"][i][:, 2] > 0.3), (d["B"][i], (60, 160, 60), 3, d["B"][i][:, 2] > 0.3), (d["pred"][i], (40, 40, 220), 2, np.ones(25, bool))):
        for a, b in EDGES:
            if seen[a] and seen[b]: cv2.line(im, px(J[a][:2]), px(J[b][:2]), col, th, cv2.LINE_AA)
    for l in range(4):
        e = d["eb"][i][l]
        if np.isnan(e).any(): continue
        col = (0, 120, 255) if d["mv"][i][l] else (120, 120, 120)
        if d["cb"][i][l] == 0: cv2.circle(im, px(e), 9, col, 2, cv2.LINE_AA)
        elif d["cb"][i][l] == 1: cv2.rectangle(im, tuple(v - 8 for v in px(e)), tuple(v + 8 for v in px(e)), col, 2)
        else: cv2.drawMarker(im, px(e), col, cv2.MARKER_TILTED_CROSS, 16, 2)
    cv2.putText(im, f"{d['row'][i]}  copy {d['err_copy'][i]:.2f}  pred {d['err_mlp'][i]:.2f} arm", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (W - 1, W - 1), (220, 220, 220), 1)
    sheet[(n // COLS) * W:(n // COLS + 1) * W, (n % COLS) * W:(n % COLS + 1) * W] = im
pathlib.Path("next_pose").mkdir(exist_ok=True); cv2.imwrite(OUT, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", OUT, sheet.shape)
