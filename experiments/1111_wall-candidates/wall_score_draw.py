"""Look at the wall candidates the wider hit rule lets through (wall_score.py), with a body (11/11).
Per wall row two panels. Left: the real move (grey = stance A, green = real stance B, marks = limb ends at B).
Right: the foot wall candidate nearest to the real wall spot among the first 5 (red = the pose the MLP gives that
candidate; orange square = the candidate's wall spot; green square = the spot the climber used; small squares = the
other 4 candidates). The right-hand body only moves that one foot: in a multi-limb row the real B also moved other limbs.
Rows = wall rows with a trusted pose, sorted by that distance, N picked evenly along the sorted list (no hand picking).
Input (in run/): what knn.load reads, wall_score.pkl (wall_score.py) or, with PKL=wall_foot.pkl, the file wall_foot.py writes.
Usage (from run/, R = <repo>, needs cv2, no torch): [PKL=wall_foot.pkl LABEL="pose model, spot not given"] PYTHONPATH=$R/src python $R/experiments/1111_wall-candidates/wall_score_draw.py
  -> run/wall_score/sheet.jpg (sheet_<PKL name>.jpg with PKL)
"""
import os, pickle, pathlib, numpy as np, cv2, knn

EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (9, 23), (10, 24), (15, 17), (16, 20), (0, 5), (0, 6)]
S, W, N, LIMB = 85, 440, 12, ("L hand", "R hand", "L foot", "R foot")
D = knn.load(); d = np.load(os.environ.get("MOVES", "moves") + ".npz"); ok = knn.ok_rows(d); A, B = np.nan_to_num(d["A"][ok]), np.nan_to_num(d["B"][ok])
PKL = os.environ.get("PKL", "wall_score.pkl"); OUT = "wall_score/sheet.jpg" if PKL == "wall_score.pkl" else f"wall_score/sheet_{pathlib.Path(PKL).stem}.jpg"
LABEL = os.environ.get("LABEL")            # PKL=wall_foot.pkl LABEL="pose model, spot not given": the spot wall_foot.py reads from the pose
R = pickle.load(open(PKL, "rb")); rows = sorted((i for i in R if np.isfinite(min(R[i]["dist"]))), key=lambda i: min(R[i]["dist"]))
print(f"{len(R)} wall rows with a trusted pose, {len(rows)} with a foot candidate for the limb that really went to the wall; nearest-candidate distance:",
      " ".join(f"{min(R[i]['dist']):.2f}" for i in rows))
pick = [rows[j] for j in np.unique(np.linspace(0, len(rows) - 1, N).round().astype(int))]


def panel(i, title, pose, col, th, seen, marks, extra=()):
    im = np.full((W, W, 3), 255, np.uint8); c = A[i][A[i][:, 2] > 0.3][:, :2].mean(0) + [0, 0.3]
    px = lambda p: tuple(int(v) for v in (np.asarray(p) - c) * S + W / 2)
    for h in D["holds"][i]: cv2.circle(im, px(h), 3, (205, 205, 205), -1, cv2.LINE_AA)
    for J, cl, t, sn in ((A[i][:, :2], (190, 190, 190), 2, A[i][:, 2] > 0.3), (pose, col, th, seen)):
        for a, b in EDGES:
            if sn[a] and sn[b]: cv2.line(im, px(J[a]), px(J[b]), cl, t, cv2.LINE_AA)
    for p, ct, cl in marks:                                                  # limb ends: circle hold, square wall, X air
        if np.isnan(p).any(): continue
        if ct == 0: cv2.circle(im, px(p), 9, cl, 2, cv2.LINE_AA)
        elif ct == 1: cv2.rectangle(im, tuple(v - 8 for v in px(p)), tuple(v + 8 for v in px(p)), cl, 2)
        else: cv2.drawMarker(im, px(p), cl, cv2.MARKER_TILTED_CROSS, 16, 2)
    for p, cl, r in extra: cv2.rectangle(im, tuple(v - r for v in px(p)), tuple(v + r for v in px(p)), cl, 2 if r > 5 else 1)
    for n, t in enumerate(title): cv2.putText(im, t, (8, 20 + 18 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (W - 1, W - 1), (220, 220, 220), 1)
    return im


ORANGE, GREEN, GREY = (0, 120, 255), (60, 160, 60), (120, 120, 120)
what = lambda mv, cb: ", ".join(f"{LIMB[l]} -> {('hold', 'wall', 'air')[min(int(cb[l]), 2)]}" for l in np.where(mv)[0])
pairs = []
for i in pick:
    r = R[i]; n = int(np.argmin(r["dist"])); l, p = r["cands"][n]; mv, cb = D["mv"][i], D["cb"][i]
    left = panel(i, [f"{D['vid'][i]}  real move", what(mv, cb)], B[i][:, :2], GREEN, 3, B[i][:, 2] > 0.3,
                 [(D["eb"][i][j], cb[j], ORANGE if mv[j] else GREY) for j in range(4)])
    right = panel(i, [(LABEL or "candidate %d of %d" % (n + 1, len(r["cands"]))) + f": {LIMB[l]} -> wall", f"{r['dist'][n]:.2f} arm ({r['dist'][n] * 47:.0f} cm) from the spot the climber used"],
                  r["pose"][n], (40, 40, 220), 2, np.ones(25, bool), [(D["ea"][i][j], D["ca"][i][j], GREY) for j in range(4) if j != l],
                  [(q, (150, 200, 255), 4) for m, (_, q) in enumerate(r["cands"]) if m != n] + [(D["eb"][i][l], GREEN, 8), (p, ORANGE, 8)])
    pairs.append(np.hstack([left, right]))
if len(pairs) % 2: pairs.append(np.full_like(pairs[0], 255))
sheet = np.vstack([np.hstack(pairs[j:j + 2]) for j in range(0, len(pairs), 2)])
pathlib.Path("wall_score").mkdir(exist_ok=True); cv2.imwrite(OUT, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", OUT, sheet.shape)
