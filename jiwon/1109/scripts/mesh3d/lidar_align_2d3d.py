"""COLMAP 모델 → 폴리캠 LiDAR(GLB, m, Y=위) 닮음 변환(배율·회전·이동)을 사진↔LiDAR 정면그림 특징점 짝으로 구한다.
정면 사진이 적거나 벽이 여러 면이라 polycam_scale.py(정사영끼리 SIFT)가 실패할 때 쓴다.
 1) LiDAR 를 벽 정면으로 펼친 그림(1px=1cm) + 픽셀별 3D 좌표 지도
 2) COLMAP 에 등록된 사진마다 SIFT 로 정면그림과 짝 → 호모그래피 RANSAC 으로 거름
 3) 사진 키포인트 근처(4px)에 COLMAP 3D 점이 있으면 (COLMAP 3D, LiDAR 3D) 짝
 4) 모든 짝으로 Umeyama(배율 포함) RANSAC
사용: python lidar_align_2d3d.py --glb wall.glb --sparse-txt colmap/sparse_txt --images imgs --out align.json
결과: cm_per_unit, T (COLMAP → LiDAR m, 4x4, 배율 포함), 짝 수, 중앙 오차(cm)
"""
import argparse, json, os, numpy as np, cv2, trimesh
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--glb", required=True); ap.add_argument("--sparse-txt", required=True); ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--max-side", type=int, default=1600)
ap.add_argument("--thr-cm", type=float, default=5.0); ap.add_argument("--res-cm", type=float, default=0.5)
a = ap.parse_args()

# 1) LiDAR 정면 그림 + xyz 지도
s = trimesh.load(a.glb); g = list(s.geometry.values())[0].copy(); g.apply_transform(s.graph.get(s.graph.nodes_geometry[0])[0])
Pp, fi = trimesh.sample.sample_surface(g, 8_000_000, seed=0)
tex = np.asarray(g.visual.material.baseColorTexture)[..., :3]
bary = trimesh.triangles.points_to_barycentric(g.triangles[fi], Pp); uv = (g.visual.uv[g.faces[fi]] * bary[:, :, None]).sum(1)
H, Wd = tex.shape[:2]; Cp = tex[np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * Wd).astype(int), 0, Wd - 1)]
fn = g.face_normals; ar = g.area_faces; k = np.abs(fn[:, 1]) < 0.8
v = (fn[k] * ar[k, None]).sum(0); v[1] = 0; v /= np.linalg.norm(v); up = np.array([0, 1., 0]); rt = np.cross(up, v)
keep = Pp[:, 1] > Pp[:, 1].min() + 0.1; P, C = Pp[keep], Cp[keep]
u, w, d = P @ rt, P @ up, P @ v; res = a.res_cm / 100
i = ((u - u.min()) / res).astype(int); j = ((w.max() - w) / res).astype(int)
img = np.full((j.max() + 1, i.max() + 1, 3), 255, np.uint8); xyz = np.full(img.shape, np.nan, np.float32)
o = np.argsort(d); img[j[o], i[o]] = C[o]; xyz[j[o], i[o]] = P[o]
img = cv2.medianBlur(img, 3)
sift = cv2.SIFT_create(20000)
gl = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY); kl, dl = sift.detectAndCompute(gl, None)
ptl = np.float32([k_.pt for k_ in kl])
print("LiDAR 정면", img.shape[:2], "특징점", len(kl), flush=True)
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))

# 2) COLMAP 사진
L = [l.rstrip("\n") for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")]
pts3 = {}
for l in open(os.path.join(a.sparse_txt, "points3D.txt")):
    if l.startswith("#"): continue
    t = l.split(); pts3[int(t[0])] = np.array(t[1:4], float)
A, B, src = [], [], []
for hdr, p2 in zip(L[::2], L[1::2]):
    name = hdr.split()[-1]; t = p2.split()
    xy = np.array(t, float).reshape(-1, 3) if t else np.zeros((0, 3))
    xy = xy[xy[:, 2] >= 0]
    if len(xy) == 0: continue
    im = cv2.imread(os.path.join(a.images, name), cv2.IMREAD_GRAYSCALE)
    sc = a.max_side / max(im.shape); ims = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    kp, dp = sift.detectAndCompute(ims, None)
    if dp is None: continue
    m = [x for x, y in flann.knnMatch(dp, dl, k=2) if x.distance < 0.8 * y.distance]
    if len(m) < 12: print(f"{name}: 짝 {len(m)} (건너뜀)"); continue
    pa = np.float32([kp[x.queryIdx].pt for x in m]) / sc; pb = ptl[[x.trainIdx for x in m]]
    Hm, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 25.0, maxIters=5000)
    if Hm is None: continue
    inl = inl.ravel().astype(bool)
    # 호모그래피는 여러 면 벽에서 느슨하게만 맞으므로, 기본행렬로도 한 번 더 거름
    if inl.sum() >= 12:
        F, inf = cv2.findFundamentalMat(pa[inl], pb[inl], cv2.FM_RANSAC, 6.0, 0.999)
        if inf is not None: idx = np.where(inl)[0][inf.ravel().astype(bool)]; inl[:] = False; inl[idx] = True
    tr = cKDTree(xy[:, :2]); dd, ii = tr.query(pa[inl], distance_upper_bound=4.0)
    n0 = 0
    for (pb_, d_, i_) in zip(pb[inl], dd, ii):
        if not np.isfinite(d_): continue
        X = xyz[int(round(pb_[1])), int(round(pb_[0]))]
        if np.isnan(X).any(): continue
        A.append(pts3[int(xy[i_, 2])]); B.append(X); src.append(name); n0 += 1
    print(f"{name}: SIFT 짝 {len(m)}, 기하 통과 {inl.sum()}, 3D 짝 {n0}", flush=True)
A, B = np.array(A), np.array(B); print("3D 짝 합계", len(A), flush=True)

def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / Xc.var(0).sum(); return s, R, my - s * R @ mx

rng = np.random.default_rng(0); best = None; thr = a.thr_cm / 100
for _ in range(20000):
    k = rng.choice(len(A), 4, replace=False)
    s_, R_, t_ = umeyama(A[k], B[k])
    if not (0.01 < s_ < 10): continue
    e = np.linalg.norm((s_ * (R_ @ A.T)).T + t_ - B, axis=1); n = (e < thr).sum()
    if best is None or n > best[0]: best = (n, e < thr)
inl = best[1]
for _ in range(3):
    s_, R_, t_ = umeyama(A[inl], B[inl]); e = np.linalg.norm((s_ * (R_ @ A.T)).T + t_ - B, axis=1); inl = e < thr
s_, R_, t_ = umeyama(A[inl], B[inl]); e = np.linalg.norm((s_ * (R_ @ A.T)).T + t_ - B, axis=1)
T = np.eye(4); T[:3, :3] = s_ * R_; T[:3, 3] = t_
per = {}
for nm, ok in zip(src, inl): per[nm] = per.get(nm, 0) + int(ok)
# 부트스트랩으로 배율 흔들림
bs = [umeyama(A[inl][kk], B[inl][kk])[0] for kk in (rng.choice(inl.sum(), inl.sum()) for _ in range(200))]
out = dict(cm_per_unit=round(float(s_ * 100), 4), cm_per_unit_95=[round(float(np.percentile(bs, 2.5) * 100), 3), round(float(np.percentile(bs, 97.5) * 100), 3)],
           pairs=int(len(A)), inliers=int(inl.sum()), median_err_cm=round(float(np.median(e[inl]) * 100), 2),
           inliers_per_image=per, T_colmap_to_lidar_m=T.tolist(), glb=a.glb)
json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print({k_: v_ for k_, v_ in out.items() if k_ not in ("T_colmap_to_lidar_m", "inliers_per_image")})
print("사진별 inlier:", per)
# 확인: 카메라 위치 (LiDAR m, y=높이)
cams = []
for hdr in L[::2]:
    t = hdr.split(); q = np.array(t[1:5], float); tt = np.array(t[5:8], float)
    w_, x_, y_, z_ = q; Rq = np.array([[1-2*(y_*y_+z_*z_), 2*(x_*y_-z_*w_), 2*(x_*z_+y_*w_)], [2*(x_*y_+z_*w_), 1-2*(x_*x_+z_*z_), 2*(y_*z_-x_*w_)], [2*(x_*z_-y_*w_), 2*(y_*z_+x_*w_), 1-2*(x_*x_+y_*y_)]])
    cams.append((t[-1], T[:3, :3] @ (-Rq.T @ tt) + T[:3, 3]))
floor = Pp[:, 1].min()
print("카메라 높이(바닥 위 m)·벽까지 거리(m):", " ".join(f"{n[:-4]}:{c[1]-floor:.2f}/{(c - P.mean(0)) @ v:.1f}" for n, c in cams))
