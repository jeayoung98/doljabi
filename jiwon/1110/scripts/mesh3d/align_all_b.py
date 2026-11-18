"""02.b벽: 전체 합친 모델(colmap_all) → LiDAR(Copy of 3.glb, m) 변환.
1) 공통 4K 프레임(ip4k/<name> = vimages/<name>)의 카메라 중심으로 colmap_all → colmap_video 닮음변환(Umeyama, RANSAC)
2) 이미 구한 colmap_video → LiDAR 변환과 합성
3) LiDAR 표면에 대고 배율 고정 강체 ICP (배율 ±4% 훑기, 1cm 안 점 비율로 고름)
결과: lidar_fit_all.json (T_colmap_to_lidar3_m, cm_per_unit, 검증 수치)
"""
import json, sys, numpy as np, open3d as o3d, trimesh
from scipy.spatial import cKDTree

W = "out/mesh3d/b_mintorange_1102/"; G = "1102암장/02.b벽 (민트-주황색 홀드 문제)/"
ALL = sys.argv[1] if len(sys.argv) > 1 else W + "server_results/colmap_wall"   # 서버(H200) 3200px dense 결과


def qrot(q):
    w_, x_, y_, z_ = q
    return np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)],
                     [2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)],
                     [2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)]])


def centers(path):
    out = {}
    for l in [l for l in open(path) if not l.startswith("#")][::2]:
        t = l.split(); R = qrot(np.array(t[1:5], float)); tt = np.array(t[5:8], float); out[t[-1]] = -R.T @ tt
    return out


def umeyama(A, B):                       # B ≈ s R A + t
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / a.var(0).sum(); return s, R, mb - s * R @ ma


ca = centers(ALL + "/sparse_txt/images.txt"); cv = centers(W + "colmap_video/sparse_txt/images.txt")
common = [n for n in ca if n.startswith("ip4k/") and n[5:] in cv]
print("등록된 사진", len(ca), "/ 공통 4K 프레임", len(common))
for k in ["gal_photo", "gal_vid", "ip4k", "ipclose", "heic"]: print("  ", k, sum(n.startswith(k + "/") for n in ca))
A = np.array([ca[n] for n in common]); B = np.array([cv[n[5:]] for n in common])
rng = np.random.default_rng(0); best = (-1, None)
for _ in range(2000):
    i = rng.choice(len(A), 4, replace=False); s, R, t = umeyama(A[i], B[i])
    e = np.linalg.norm(A @ (s * R).T + t - B, axis=1); inl = e < 0.02 * np.ptp(B, 0).max()
    if inl.sum() > best[0]: best = (inl.sum(), inl)
s, R, t = umeyama(A[best[1]], B[best[1]])
e = np.linalg.norm(A @ (s * R).T + t - B, axis=1)
Tm = np.array(json.load(open(W + "lidar_fit_video.json"))["T_colmap_to_lidar3_m"])
print("공통 프레임 inlier", best[0], "/", len(A), " 카메라 중심 오차 중앙", round(float(np.median(e[best[1]]) * 28.75), 2), "cm")
S = np.eye(4); S[:3, :3] = s * R; S[:3, 3] = t; T0 = Tm @ S        # all → video → LiDAR

# ---- LiDAR 표면에 맞춤
sc = trimesh.load(G + "Copy of 3.glb"); L = list(sc.geometry.values())[0].copy(); L.apply_transform(sc.graph.get(sc.graph.nodes_geometry[0])[0])
Ls = trimesh.sample.sample_surface(L, 1_000_000, seed=0)[0]
tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Ls)); tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
kL = cKDTree(Ls)
pc = o3d.io.read_point_cloud(ALL + "/dense/fused.ply"); pc = pc.voxel_down_sample(0.01 / (np.cbrt(np.linalg.det(T0[:3, :3])) + 1e-12)); X0 = np.asarray(pc.points)   # LiDAR 정합엔 약 1cm 간격이면 충분
print("fused 점(다운샘플)", len(X0))


def score(T):
    X = X0 @ T[:3, :3].T + T[:3, 3]; d = kL.query(X)[0]; return (d < 0.01).mean(), np.median(d)


print("합성만 했을 때: 1cm 안", *np.round(score(T0), 4))
res = []
for f in np.arange(0.96, 1.041, 0.01):
    Ts = T0.copy(); c = X0.mean(0) @ T0[:3, :3].T + T0[:3, 3]
    Ts[:3, :3] *= f; Ts[:3, 3] = f * (T0[:3, 3] - c) + c          # 점 무게중심 기준으로 배율만 바꿈
    X = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X0 @ Ts[:3, :3].T + Ts[:3, 3]))
    r = o3d.pipelines.registration.registration_icp(X, tgt, 0.03, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane())
    T = r.transformation @ Ts; fr, md = score(T); res.append((fr, f, md, T)); print(f"  배율 x{f:.2f}: 1cm 안 {fr:.3f}, 중앙 {md * 100:.2f}cm")
fr, f, md, T = max(res, key=lambda r: r[0])
cpu = 100 * np.cbrt(np.linalg.det(T[:3, :3]))
print("고른 배율", f, "→", round(cpu, 3), "cm/unit, 1cm 안", round(fr, 3), "중앙", round(md * 100, 2), "cm")
json.dump(dict(T_colmap_to_lidar3_m=T.tolist(), cm_per_unit=cpu, frac_within_1cm=fr, median_cm=md * 100, scale_factor_vs_video_chain=f,
               n_common=int(len(A)), n_inlier=int(best[0])), open(W + "lidar_fit_all.json", "w"), indent=1)
