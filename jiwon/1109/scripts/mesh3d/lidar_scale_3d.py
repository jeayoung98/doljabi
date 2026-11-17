"""폴리캠 LiDAR(GLB, m) ↔ COLMAP 점구름(단위 없음)을 3D 점끼리 직접 맞춰 cm 배율을 구한다.
정면 사진이 없어 polycam_scale.py(정사영 SIFT)가 실패할 때 쓴다.
배율 후보를 여러 개 두고, 각각 FPFH 전역 정합 → ICP 를 돌려 가장 잘 겹치는(fitness 높고 rmse 낮은) 배율을 고른 뒤 세밀하게 다시 찾는다.
사용: python lidar_scale_3d.py --glb wall.glb --ply colmap/dense/fused.ply --out scale.json [--lo 15 --hi 120]
"""
import argparse, json, numpy as np, open3d as o3d, trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--glb", required=True); ap.add_argument("--ply", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--lo", type=float, default=15); ap.add_argument("--hi", type=float, default=120)
ap.add_argument("--voxel", type=float, default=0.04, help="m 단위 정합 격자")
a = ap.parse_args()
V = a.voxel

s = trimesh.load(a.glb); g = list(s.geometry.values())[0].copy(); g.apply_transform(s.graph.get(s.graph.nodes_geometry[0])[0])
Pl = trimesh.sample.sample_surface(g, 800_000, seed=0)[0]
L = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pl)).voxel_down_sample(V)

pc = o3d.io.read_point_cloud(a.ply); P = np.asarray(pc.points)
c = np.median(P, 0); d = np.linalg.norm(P - c, axis=1); P = P[d < np.quantile(d, 0.97)]   # 멀리 튄 점 제거
P = P - P.mean(0)

def feat(pcd):
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=V * 3, max_nn=30))
    return o3d.pipelines.registration.compute_fpfh_feature(pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=V * 6, max_nn=100))
fL = feat(L)

def trial(cm, seeds=3):
    S = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P * cm / 100)).voxel_down_sample(V)
    fS = feat(S); best = None
    for sd in range(seeds):
        o3d.utility.random.seed(sd)
        r = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            S, L, fS, fL, True, V * 1.5, o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
            [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9), o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(V * 1.5)],
            o3d.pipelines.registration.RANSACConvergenceCriteria(400000, 0.999))
        icp = o3d.pipelines.registration.registration_icp(S, L, V * 1.0, r.transformation, o3d.pipelines.registration.TransformationEstimationPointToPlane())
        icp2 = o3d.pipelines.registration.registration_icp(S, L, V * 0.5, icp.transformation, o3d.pipelines.registration.TransformationEstimationPointToPlane())
        if best is None or icp2.fitness > best[0]: best = (icp2.fitness, icp2.inlier_rmse, icp2.transformation)
    return best

rows = []
for cm in np.geomspace(a.lo, a.hi, 14):
    f, e, T = trial(cm); rows.append((cm, f, e, T)); print("cm/unit %6.1f  fitness %.3f  rmse %.4f" % (cm, f, e), flush=True)
cm0 = max(rows, key=lambda r: r[1])[0]
print("--- 세밀하게", flush=True)
for cm in cm0 * np.linspace(0.88, 1.12, 13):
    f, e, T = trial(cm, 4); rows.append((cm, f, e, T)); print("cm/unit %6.2f  fitness %.3f  rmse %.4f" % (cm, f, e), flush=True)
best = max(rows, key=lambda r: r[1] - 2 * r[2] / V * 0.1)
# 최종: 배율까지 같이 푸는 ICP (점 대 점, with_scaling)
S = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P * best[0] / 100)).voxel_down_sample(V / 2)
Lf = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pl))
r = o3d.pipelines.registration.registration_icp(S, Lf, V * 0.5, best[3], o3d.pipelines.registration.TransformationEstimationPointToPoint(True),
                                                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200))
k = np.cbrt(abs(np.linalg.det(r.transformation[:3, :3])))
out = dict(cm_per_unit=round(float(best[0] * k), 3), coarse_cm_per_unit=round(float(best[0]), 3), fitness=round(r.fitness, 3),
           rmse_cm=round(r.inlier_rmse * 100, 2), T_colmap_scaled_to_lidar=r.transformation.tolist())
json.dump(out, open(a.out, "w"), indent=1); print({k_: v for k_, v in out.items() if k_ != "T_colmap_scaled_to_lidar"})
