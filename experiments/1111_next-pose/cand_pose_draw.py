"""Draw the recommendation with a body: per test row the real move, then the first 3 picks in efficiency order (11/11).
Grey = stance A, green = the real arrival stance, red = the pose cand_pose.py predicts for that pick. Marks = limb ends
after the move (circle hold, square wall, X air; orange = the limb that moves). Dots = holds this attempt touched.
Last column (when run/tf_misses/cands_wall.pkl is there, cands_wall.py): the foot wall options kept beside the list,
numbered best first (orange squares), red = the body for option 1, green square = the wall spot the climber used.
Rows are picked at random (seed 0) among rows with at least 3 picks: 3 rows with a real wall arrival, 2 without.
Input (in run/): what cand_pose.py reads, plus its cand_pose.pkl.
Usage (from run/, R = <repo>, needs cv2, no torch): PYTHONPATH=$R/src python $R/experiments/1111_next-pose/cand_pose_draw.py  -> run/cand_pose/sheet.jpg
"""
import os, pickle, pathlib, numpy as np, cv2, knn

EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (9, 23), (10, 24), (15, 17), (16, 20), (0, 5), (0, 6)]
S, W, N, PICKS, LIMB = 85, 440, 5, 3, ("L hand", "R hand", "L foot", "R foot")
D = knn.load(); d = np.load(os.environ.get("MOVES", "moves") + ".npz"); ok = knn.ok_rows(d); A, B = np.nan_to_num(d["A"][ok]), np.nan_to_num(d["B"][ok])
CA = pickle.load(open("tf_misses/cands.pkl", "rb")); C = pickle.load(open("cand_pose.pkl", "rb")); phys = {i: c for i, _, c in pickle.load(open("eff_rank.pkl", "rb"))["res"]}
WP = pathlib.Path("tf_misses/cands_wall.pkl"); CW = pickle.load(open(WP, "rb")) if WP.exists() else {}
PW = pickle.load(open("tf_misses/cands_wall_pose.pkl", "rb")) if CW else {}
okr = [i for i in C["rows"] if len(C["order"][i]) >= PICKS]; isw = lambda i: bool((D["mv"][i] & (D["cb"][i] == 1)).any()); rng = np.random.default_rng(0)
rows = list(rng.choice([i for i in okr if isw(i)], 3, replace=False)) + list(rng.choice([i for i in okr if not isw(i)], N - 3, replace=False)) if CW else rng.choice(okr, N, replace=False)
sheet = np.full((W * N, W * (PICKS + 1 + bool(CW)), 3), 255, np.uint8)


def panel(i, title, pose, col, th, seen, mv, eb, cb, extra=()):
    im = np.full((W, W, 3), 255, np.uint8); c = A[i][A[i][:, 2] > 0.3][:, :2].mean(0) + [0, -0.4]
    px = lambda p: tuple(int(v) for v in (np.asarray(p) - c) * S + W / 2)
    for h in D["holds"][i]: cv2.circle(im, px(h), 3, (205, 205, 205), -1, cv2.LINE_AA)
    for J, cl, t, sn in ((A[i][:, :2], (190, 190, 190), 2, A[i][:, 2] > 0.3), (pose, col, th, seen)):
        for a, b in EDGES:
            if sn[a] and sn[b]: cv2.line(im, px(J[a]), px(J[b]), cl, t, cv2.LINE_AA)
    for l in range(4):
        if np.isnan(eb[l]).any(): continue
        cl = (0, 120, 255) if mv[l] else (120, 120, 120)
        if cb[l] == 0: cv2.circle(im, px(eb[l]), 9, cl, 2, cv2.LINE_AA)
        elif cb[l] == 1: cv2.rectangle(im, tuple(v - 8 for v in px(eb[l])), tuple(v + 8 for v in px(eb[l])), cl, 2)
        else: cv2.drawMarker(im, px(eb[l]), cl, cv2.MARKER_TILTED_CROSS, 16, 2)
    for q, lab, cl in extra:                                               # small squares: other wall options (numbered), the real wall spot
        cv2.rectangle(im, tuple(v - 5 for v in px(q)), tuple(v + 5 for v in px(q)), cl, 2 if not lab else 1)
        if lab: cv2.putText(im, lab, (px(q)[0] + 7, px(q)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, cl, 1, cv2.LINE_AA)
    for n, t in enumerate(title): cv2.putText(im, t, (8, 20 + 18 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (W - 1, W - 1), (220, 220, 220), 1)
    return im


what = lambda mv, cb: ", ".join(f"{LIMB[l]} -> {('hold', 'wall', 'air')[min(int(cb[l]), 2)]}" for l in np.where(mv)[0])
for r, i in enumerate(rows):
    ims = [panel(i, [f"{D['vid'][i]}  real move", what(D["mv"][i], D["cb"][i])], B[i][:, :2], (60, 160, 60), 3, B[i][:, 2] > 0.3, D["mv"][i], D["eb"][i], D["cb"][i])]
    for n, k in enumerate(C["order"][i][:PICKS]):
        mv, tgt, ct = CA[i][k]; x = phys[i][k]
        ims.append(panel(i, [f"pick {n + 1}" + ("  = the real move" if C["is_real"][i][k] else ""), what(mv, ct), f"hand load {x['effort']:.2f}, toward the top {x['progress']:.2f} arm"],
                         C["pose"][i][k], (40, 40, 220), 2, np.ones(25, bool), mv, np.where(mv[:, None], tgt, D["ea"][i]), np.where(mv, ct, D["ca"][i])))
    if CW:
        cw = CW.get(int(i), []); real = [(D["eb"][i][l], "", (60, 160, 60)) for l in np.where(D["mv"][i] & (D["cb"][i] == 1))[0]]
        if cw and int(i) in PW:
            m, e, b = cw[0]; ex = [(x[1][x[0].argmax()], str(n + 1), (0, 120, 255)) for n, x in enumerate(cw)]
            ims.append(panel(i, [f"foot wall options ({len(cw)}), best first", f"red = the body for option 1 ({LIMB[int(m.argmax())]} -> wall)"],
                             PW[int(i)][0], (40, 40, 220), 2, np.ones(25, bool), m, e, b, ex + real))
        else: ims.append(panel(i, ["foot wall options: none (no trusted pose or none passed)"], A[i][:, :2], (190, 190, 190), 1, A[i][:, 2] > 0.3, np.zeros(4, bool), D["ea"][i], D["ca"][i], real))
    sheet[r * W:(r + 1) * W] = np.hstack(ims)
pathlib.Path("cand_pose").mkdir(exist_ok=True); cv2.imwrite("cand_pose/sheet.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote cand_pose/sheet.jpg", sheet.shape)
