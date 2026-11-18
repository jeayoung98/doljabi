"""Per pair: pick climber, sync frames, estimate focal + relative pose from joint correspondences,
triangulate 3D skeleton. Writes out3d/<samsung>.json."""
import sys, json, pathlib, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

W, H = 1080, 1920
C = np.array([W / 2, H / 2])
# container fps lies for high-frame-rate clips (one Samsung clip is 120fps), so derive fps from frame count
DUR = {pathlib.Path(r["name"]).stem: r["dur"] for r in map(json.loads, open("meta.jsonl"))}
pose_dir, out_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out_dir.mkdir(exist_ok=True)
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def climber(npz):
    """(n_frames,17,3) keypoints of the climber: the track whose box top travels furthest vertically
    (bystanders and the filmer don't climb). Gaps filled by nearest detection."""
    d = np.load(npz)
    n, fr, tid, box, kp = int(d["n_frames"]), d["frame"], d["tid"], d["box"], d["kpts"]
    out = np.zeros((n, 17, 3))
    if len(fr) == 0:
        return out
    ids, cnt = np.unique(tid[tid >= 0], return_counts=True)
    rise = [np.ptp(np.percentile(box[tid == k, 1], [5, 95])) if c > 30 else 0 for k, c in zip(ids, cnt)]
    main = ids[np.argmax(rise)]
    ctr = (box[:, :2] + box[:, 2:]) / 2
    last = np.median(ctr[tid == main], 0)
    for f in range(n):
        m = np.where(fr == f)[0]
        if not len(m):
            continue
        j = m[tid[m] == main]
        if len(j):  # tracker occasionally reuses one id for several boxes in a frame
            j = j[np.argmin(np.linalg.norm(ctr[j] - last, axis=1))]
        else:  # ponytail: nearest-to-last heuristic, swap for re-id if climbers cross
            dist = np.linalg.norm(ctr[m] - last, axis=1)
            if dist.min() > 0.15 * H:
                continue
            j = m[np.argmin(dist)]
        out[f] = kp[j]
        last = ctr[j]
    return out


def K(f):
    return np.array([[f, 0, C[0]], [0, f, C[1]], [0, 0, 1]])


def rot(r):
    return cv2.Rodrigues(np.asarray(r, float))[0]


def sampson(params, a, b):
    f1, f2, r, t = params[0], params[1], params[2:5], params[5:8]
    t = t / np.linalg.norm(t)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K(f2)).T @ tx @ rot(r) @ np.linalg.inv(K(f1))
    x1 = np.c_[a, np.ones(len(a))]; x2 = np.c_[b, np.ones(len(b))]
    Fx1 = x1 @ F.T; Ftx2 = x2 @ F
    num = np.sum(x2 * Fx1, 1)
    return num / np.sqrt(Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2)


def triangulate(P1, P2, a, b):
    X = cv2.triangulatePoints(P1, P2, a.T.astype(float), b.T.astype(float))
    return (X[:3] / X[3]).T


def reproj(P, X):
    x = np.c_[X, np.ones(len(X))] @ P.T
    return x[:, :2] / x[:, 2:]


def solve(a, b, fixed=None):
    """Grid over focal pairs with essential RANSAC, then refine focals+pose on Sampson error.
    fixed=(f1,f2): one device-wide focal per phone, only pose is refined."""
    best = None
    sub = np.random.default_rng(0).choice(len(a), min(len(a), 2000), replace=False)
    grid = [fixed] if fixed else [(f1, f2) for f1 in np.arange(600, 2201, 200) for f2 in np.arange(600, 2201, 200)]
    for f1, f2 in grid:
        if True:
            na = (a[sub] - C) / f1; nb = (b[sub] - C) / f2
            E, inl = cv2.findEssentialMat(na, nb, np.eye(3), cv2.RANSAC, 0.999, 4.0 / max(f1, f2))
            if E is None or E.shape != (3, 3):
                continue
            n, R, t, inl2 = cv2.recoverPose(E, na, nb, np.eye(3), mask=inl.copy())
            if best is None or n > best[0]:
                best = (n, f1, f2, R, t, inl2.ravel() > 0)
    n, f1, f2, R, t, _ = best
    x0 = np.r_[f1, f2, cv2.Rodrigues(R)[0].ravel(), t.ravel()]
    inl = np.abs(sampson(x0, a, b)) < 4.0
    if fixed:
        res = least_squares(lambda q: sampson(np.r_[f1, f2, q], a[inl], b[inl]), x0[2:], loss="soft_l1", f_scale=3.0)
        p = np.r_[f1, f2, res.x]
    else:
        res = least_squares(sampson, x0, args=(a[inl], b[inl]), loss="soft_l1", f_scale=3.0,
                            bounds=([400, 400] + [-np.inf] * 6, [3000, 3000] + [np.inf] * 6))
        p = res.x
    return p[0], p[1], rot(p[2:5]), p[5:8] / np.linalg.norm(p[5:8]), inl


def run(g, fixed=None):
    s, i, off = g["samsung"], g["iphone"], g["offset"]
    ks, ki = climber(pose_dir / f"{s}.npz"), climber(pose_dir / f"{i}.npz")
    fps_s, fps_i = len(ks) / DUR[s], len(ki) / DUR[i]
    step = max(1, round(fps_s / 30))  # output at ~30fps
    fs = np.arange(0, len(ks), step)
    fi = np.round((fs / fps_s - off) * fps_i).astype(int)
    ok = (fi >= 0) & (fi < len(ki))
    fs, fi = fs[ok], fi[ok]
    A, B = ks[fs], ki[fi]  # (T,17,3)
    m = (A[..., 2] > 0.6) & (B[..., 2] > 0.6)
    a, b = A[..., :2][m], B[..., :2][m]
    f1, f2, R, t, inl = solve(a, b, fixed)
    P1 = K(f1) @ np.c_[np.eye(3), np.zeros(3)]
    P2 = K(f2) @ np.c_[R, t]
    def tri(B):
        X = triangulate(P1, P2, A[..., :2].reshape(-1, 2), B[..., :2].reshape(-1, 2)).reshape(len(fs), 17, 3)
        e1 = np.linalg.norm(reproj(P1, X.reshape(-1, 3)) - A[..., :2].reshape(-1, 2), axis=1).reshape(len(fs), 17)
        e2 = np.linalg.norm(reproj(P2, X.reshape(-1, 3)) - B[..., :2].reshape(-1, 2), axis=1).reshape(len(fs), 17)
        return X, e1, e2
    # pose models often mirror left/right in one view; keep whichever labeling reprojects better per frame
    X, e1, e2 = tri(B)
    Xf, e1f, e2f = tri(B[:, FLIP])
    sw = np.median(e1f + e2f, 1) < np.median(e1 + e2, 1)
    X[sw], e1[sw], e2[sw], B[sw] = Xf[sw], e1f[sw], e2f[sw], B[sw][:, FLIP]
    valid = (A[..., 2] > 0.3) & (B[..., 2] > 0.3) & (e1 < 25) & (e2 < 25)
    # metric scale: median shoulder-hip-knee-ankle chain = 0.779 x measured height (Drillis: torso 0.288 + thigh 0.245 + shank 0.246)
    def bl(i, j, X=X):
        v = valid[:, i] & valid[:, j]
        return np.median(np.linalg.norm(X[v, i] - X[v, j], axis=1)) if v.sum() > 10 else np.nan
    chain = np.nanmean([bl(5, 11) + bl(11, 13) + bl(13, 15), bl(6, 12) + bl(12, 14) + bl(14, 16)])
    scale = 0.779 * g["height"] / chain
    X *= scale
    # world = cam1 with y up; then tilt so mean torso (hip->shoulder) is vertical
    # ponytail: torso-as-gravity leans on steep overhangs; use wall vanishing lines if that matters
    X = X * np.array([1, -1, -1])
    tv = valid[:, [5, 6, 11, 12]].all(1)
    up = (X[tv][:, [5, 6]].mean(1) - X[tv][:, [11, 12]].mean(1)).mean(0)
    up /= np.linalg.norm(up)
    ax = np.cross(up, [0, 1, 0]); ang = np.arctan2(np.linalg.norm(ax), up[1])
    Rg = rot(ax / (np.linalg.norm(ax) + 1e-9) * ang)
    X = X @ Rg.T
    floor = np.percentile(X[valid[:, 15] | valid[:, 16]][:, [15, 16], 1], 2)
    X[..., 1] -= floor
    # smooth valid runs
    Xs = X.copy()
    for j in range(17):
        v = valid[:, j]
        if v.sum() > 15:
            idx = np.where(v)[0]
            for k in range(3):
                Xs[idx, j, k] = savgol_filter(X[idx, j, k], 9, 2)
    bones = {f"{i}-{j}": round(float(np.nanstd(np.linalg.norm(Xs[valid[:, i] & valid[:, j], i] - Xs[valid[:, i] & valid[:, j], j], axis=1))) * 100, 1)
             for i, j in BONES}
    cams = np.array([[0, 0, 0], (-R.T @ t) * scale]) * np.array([1, -1, -1]) @ Rg.T - [0, floor, 0]
    cam_R = Rg @ np.diag([1, -1, -1])  # Samsung camera-to-world rotation (x right, y down, z forward in camera)
    # wall plane n.x = d through the contacts, same convention as the stance engine (holds on z = 0): hand point =
    # wrist + 0.35 forearm (fit_pose.py), feet = ankles (COCO has no toes). Only contacts held still (on a hold) count.
    # ponytail: one plane per wall; volumes/kinks in the wall are flattened onto it
    hand = {9: Xs[:, 9] + 0.35 * (Xs[:, 9] - Xs[:, 7]), 10: Xs[:, 10] + 0.35 * (Xs[:, 10] - Xs[:, 8])}
    pts = []
    for j, e in ((9, 7), (10, 8), (15, None), (16, None)):
        v = valid[:, j] & (valid[:, e] if e else True)
        Y = hand[j] if e else Xs[:, j]
        still = np.zeros(len(Y), bool)
        still[2:-2] = v[2:-2] & v[4:] & v[:-4] & (np.linalg.norm(Y[4:] - Y[:-4], axis=1) < 0.03)  # < 3 cm over 4 frames
        pts.append(Y[still])
    P = np.concatenate(pts)
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][2]
    n *= np.sign(n @ (cams[0] - c))  # face the Samsung camera
    if -n @ cam_R[:, 2] < 0.5:  # >60 deg off the view: the fit took a lateral direction, fall back to a vertical wall
        n = -cam_R[:, 2] * [1, 0, 1]; n /= np.linalg.norm(n)
    wall = [*n.round(4), round(float(n @ c + np.median((P - c) @ n)), 4)]
    hips = (Xs[:, 11] + Xs[:, 12]) / 2
    hz = (hips[valid[:, 11] & valid[:, 12]] @ n - wall[3]) * 100
    # wingspan check: shoulder width + both arms (shoulder-elbow-wrist) + 2 hands (0.108 x height, Drillis)
    arms = bl(5, 6, Xs) + bl(5, 7, Xs) + bl(7, 9, Xs) + bl(6, 8, Xs) + bl(8, 10, Xs)
    extra = dict(n_contacts=int(len(P)), hip_wall_cm=np.percentile(hz, [25, 50, 75]).round(1).tolist(),
                 wall_tilt_deg=round(float(np.degrees(np.arcsin(n[1]))), 1),
                 wingspan_est=round(float(arms + 2 * 0.108 * g["height"]), 3))
    stats = dict(f_samsung=round(f1), f_iphone=round(f2), n_corr=int(len(a)), inlier=round(float(inl.mean()), 3),
                 lr_swapped=round(float(sw.mean()), 3),
                 reproj_px=round(float(np.median(np.r_[e1[valid], e2[valid]])), 2),
                 valid_ratio=round(float(valid.mean()), 3), bone_std_cm=bones, **extra)
    print("wall n", wall, "angle to view", round(float(np.degrees(np.arccos(-n @ cam_R[:, 2]))), 1), flush=True)
    json.dump(dict(g, **stats, fps=fps_s / step, cams=cams.round(3).tolist(), cam_R=cam_R.round(5).tolist(), wall_plane=wall,
                   frames=[[[round(float(c), 3) for c in p] if v else None for p, v in zip(Xs[k], valid[k])]
                           for k in range(len(fs))]),
              open(out_dir / f"{s}.json", "w"))
    print(s, i, json.dumps(stats), flush=True)


if __name__ == "__main__":
    groups = json.load(open(sys.argv[3]))
    args = sys.argv[4:]
    fixed = None
    if args and args[0].startswith("--f="):
        fixed = tuple(float(v) for v in args.pop(0)[4:].split(","))
    for g in groups:
        if args and g["samsung"] not in args:
            continue
        run(g, fixed)
