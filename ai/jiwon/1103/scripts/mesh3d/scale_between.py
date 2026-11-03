"""두 COLMAP 복원(A, B) 사이의 크기 비율을 구한다: 사진끼리 SIFT 로 같은 지점을 찾고, 각자의 dense 깊이맵으로 3D 로 올려
3D-3D 짝을 만든 뒤 RANSAC + Umeyama(닮음 변환)로 B→A 배율을 추정. A 의 cm 배율을 알면 B 의 cm 배율 = 배율 × A.
"""
import argparse, os, random
import numpy as np
import cv2
from hold_relief import qvec2rot
from hold_lift_io import read_depth, load_views

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True, help="A dense 폴더 (images/, stereo/, 그리고 dense_txt 경로는 --a-txt)")
ap.add_argument("--a-txt", required=True); ap.add_argument("--b", required=True); ap.add_argument("--b-txt", required=True)
ap.add_argument("--b-pick", default="", help="B 에서 쓸 사진 이름 접두어들 (쉼표)")
ap.add_argument("--pairs", type=int, default=60)
ap.add_argument("--save", help="B→A 닮음 변환(s, R, t)을 저장할 npz 경로 (X_A = s R X_B + t)")
a = ap.parse_args()

VA, VB = load_views(a.a_txt), load_views(a.b_txt)
if a.b_pick: VB = [v for v in VB if any(v["name"].startswith(p) for p in a.b_pick.split(","))]
sift = cv2.SIFT_create(6000)
def feat(dense, v):
    im = cv2.imdecode(np.fromfile(os.path.join(dense, "images", v["name"]), np.uint8), 0)
    k, d = sift.detectAndCompute(im, None)
    D = read_depth(os.path.join(dense, "stereo", "depth_maps", v["name"] + ".geometric.bin"))
    return np.float32([p.pt for p in k]), d, D
def lift(v, D, uv):
    W, H, (fx, fy, cx, cy) = v["cam"]
    s = D.shape[1] / W
    iu = np.clip(np.round(uv[:, 0] * s).astype(int), 0, D.shape[1] - 1); iv = np.clip(np.round(uv[:, 1] * s).astype(int), 0, D.shape[0] - 1)
    z = D[iv, iu]
    Xc = np.stack([(uv[:, 0] - cx) / fx * z, (uv[:, 1] - cy) / fy * z, z], -1)
    return (Xc - v["t"]) @ v["R"], z > 0                               # 월드 = R^T (Xc - t)

random.seed(0)
FA = {v["name"]: feat(a.a, v) for v in VA}
XA, XB = [], []
bf = cv2.BFMatcher()
for vb in random.sample(VB, min(len(VB), a.pairs)):
    kb, db, Db = feat(a.b, vb)
    if db is None: continue
    for va in VA:
        ka, da, Da = FA[va["name"]]
        m = [x for x, y in bf.knnMatch(db, da, k=2) if x.distance < 0.7 * y.distance]
        if len(m) < 25: continue
        pb = kb[[x.queryIdx for x in m]]; pa = ka[[x.trainIdx for x in m]]
        F, inl = cv2.findFundamentalMat(pb, pa, cv2.FM_RANSAC, 2.0, 0.999)
        if F is None or inl.sum() < 20: continue
        pb, pa = pb[inl.ravel() == 1], pa[inl.ravel() == 1]
        xb, okb = lift(vb, Db, pb); xa, oka = lift(va, Da, pa)
        ok = okb & oka; XB.append(xb[ok]); XA.append(xa[ok])
XA, XB = np.concatenate(XA), np.concatenate(XB)
print("3D 짝", len(XA))

def umeyama(X, Y):          # Y ≈ s R X + t
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d]); R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (Xc ** 2).sum(1).mean()
    return s, R, my - s * R @ mx
best = (0, None)
span = np.linalg.norm(np.ptp(XA, 0))
for _ in range(3000):
    idx = np.random.choice(len(XA), 4, replace=False)
    s, R, t = umeyama(XB[idx], XA[idx])
    if not np.isfinite(s) or s <= 0: continue
    err = np.linalg.norm(XB @ (s * R).T + t - XA, axis=1)
    n_in = (err < 0.01 * span).sum()
    if n_in > best[0]: best = (n_in, (err < 0.01 * span))
s, R, t = umeyama(XB[best[1]], XA[best[1]])
err = np.linalg.norm(XB[best[1]] @ (s * R).T + t - XA[best[1]], axis=1)
print("inliers", best[0], "scale B->A %.4f" % s, "median err %.4f (A 단위)" % np.median(err))
if a.save: np.savez(a.save, s=s, R=R, t=t)
