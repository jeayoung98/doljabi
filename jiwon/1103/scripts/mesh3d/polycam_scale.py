"""폴리캠 LiDAR 스캔(GLB, 실제 m 단위) ↔ COLMAP 복원(단위 없음) → COLMAP 1단위가 몇 cm 인지.

두 3D 를 각자 벽 정면으로 펼친 사진(정사영)으로 만들고, SIFT 로 같은 지점을 찾아 닮음 변환의 배율을 잰다.
- 폴리캠 정사영: 1px = 1cm. 위쪽 = 폴리캠의 Y(중력).
- COLMAP 정사영: 1px = res 단위. 위쪽 = 카메라 평균 위쪽.
배율이 여러 확대 비율에서 비슷하게 나와야 믿을 만하다 (예: 1.54~1.55).
사용: python polycam_scale.py --glb wall.glb --ply colmap/dense/fused.ply --sparse-txt colmap/sparse_txt --out scale.json
"""
import argparse, json, os
import numpy as np
import cv2
import open3d as o3d
import trimesh
from hold_relief import qvec2rot


def ortho(P, C, n, up, res, depth_keep=0.95):
    n = n / np.linalg.norm(n); up = up - (up @ n) * n; up /= np.linalg.norm(up); rt = np.cross(up, n)
    c = P.mean(0); u, v, h = (P - c) @ rt, (P - c) @ up, (P - c) @ n
    k = np.abs(h - np.median(h)) < np.quantile(np.abs(h - np.median(h)), depth_keep)
    u, v, h, C = u[k], v[k], h[k], C[k]
    i = ((u - u.min()) / res).astype(int); j = ((v.max() - v) / res).astype(int)
    img = np.full((j.max() + 1, i.max() + 1, 3), 255, np.uint8); o = np.argsort(h); img[j[o], i[o]] = C[o]
    return cv2.medianBlur(img, 3)


ap = argparse.ArgumentParser()
ap.add_argument("--glb", required=True); ap.add_argument("--ply", required=True); ap.add_argument("--sparse-txt", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--check", help="겹쳐 본 확인 그림 저장 경로")
a = ap.parse_args()

# 폴리캠: 표면에서 색 있는 점 뽑기
s = trimesh.load(a.glb); g = list(s.geometry.values())[0].copy(); g.apply_transform(s.graph.get(s.graph.nodes_geometry[0])[0])
Pp, fi = trimesh.sample.sample_surface(g, 1_500_000, seed=0)
tex = np.asarray(g.visual.material.baseColorTexture)[..., :3]
bary = trimesh.triangles.points_to_barycentric(g.triangles[fi], Pp); uvp = (g.visual.uv[g.faces[fi]] * bary[:, :, None]).sum(1)
H, W = tex.shape[:2]
Cp = tex[np.clip(((1 - uvp[:, 1]) * H).astype(int), 0, H - 1), np.clip((uvp[:, 0] * W).astype(int), 0, W - 1)]
upP = np.array([0, 1.0, 0])
# 벽 = 가장 큰 '세워진' 평면 (바닥 매트처럼 누운 평면은 건너뜀)
rest = Pp[::5]
for _ in range(6):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rest)); pm, inl = pc.segment_plane(0.02, 3, 3000)
    if abs(np.array(pm[:3]) @ upP) < 0.7: break
    rest = np.delete(rest, inl, axis=0)
B = ortho(Pp, Cp, np.array(pm[:3]), upP, 0.01)                                 # 1px = 1cm

# COLMAP
pcc = o3d.io.read_point_cloud(a.ply); P = np.asarray(pcc.points); C = (np.asarray(pcc.colors) * 255).astype(np.uint8)
pm2, _ = pcc.segment_plane(0.02 * np.ptp(P, 0).max() / 10, 3, 3000)
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")][::2]
Rs = [qvec2rot(np.array(l.split()[1:5], float)) for l in L]
upC = np.mean([-R[1] for R in Rs], 0)
span = np.ptp(P, 0).max(); res = span / 600
A = ortho(P, C, np.array(pm2[:3]), upC, res)

sift = cv2.SIFT_create(8000); rows = []
kb, db = sift.detectAndCompute(cv2.cvtColor(B, cv2.COLOR_RGB2GRAY), None)
for sa in (1.0, 1.5, 2.0, 2.5):
    for flip_n in (False, True):                                               # 평면 법선 부호가 반대일 수 있음 → 좌우 뒤집어 봄
        A2 = cv2.flip(A, 1) if flip_n else A
        As = cv2.resize(A2, None, fx=sa, fy=sa, interpolation=cv2.INTER_CUBIC)
        ka, da = sift.detectAndCompute(cv2.cvtColor(As, cv2.COLOR_RGB2GRAY), None)
        if da is None: continue
        g_ = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.8 * y.distance]
        if len(g_) < 8: continue
        pa = np.float32([ka[x.queryIdx].pt for x in g_]) / sa; pb = np.float32([kb[x.trainIdx].pt for x in g_])
        M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=6, maxIters=20000)
        if M is None or np.sqrt(abs(np.linalg.det(M[:, :2]))) < 0.05: continue        # 한 점으로 뭉친 엉터리 변환
        rows.append(dict(zoom=sa, flip=flip_n, inliers=int(inl.sum()), cm_per_unit=float(np.sqrt(abs(np.linalg.det(M[:, :2]))) / res), M=M, A=A2))
rows.sort(key=lambda r: -r["inliers"])
best = rows[0]; same = [r["cm_per_unit"] for r in rows if r["flip"] == best["flip"] and r["inliers"] >= 0.5 * best["inliers"]]
for r in rows: print("zoom %.1f flip %s inliers %3d cm/unit %.2f" % (r["zoom"], r["flip"], r["inliers"], r["cm_per_unit"]))
out = dict(cm_per_unit=round(float(np.median(same)), 3), spread=round(float(np.ptp(same)), 3), inliers=best["inliers"])
json.dump(out, open(a.out, "w"), indent=1); print(out)
if best["inliers"] < 20: print("!! 같은 지점이 20개 미만 → 믿기 어려움. 정면 사진이 비슷하게 겹치는지 --check 그림으로 확인")
if a.check:
    Wp = cv2.warpAffine(best["A"], best["M"], (B.shape[1], B.shape[0]), borderValue=(255, 255, 255))
    cv2.imwrite(a.check, cv2.cvtColor(cv2.addWeighted(B, .5, Wp, .5, 0), cv2.COLOR_RGB2BGR))
