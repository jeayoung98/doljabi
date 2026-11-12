"""오른쪽 벽 조각 21(노란 볼륨)을 점 구름의 노란 점에 맞춤(ICP, 크기 포함) → 그 위 조각 7212·7213·7214 도 같은 변환."""
import sys, json, numpy as np, open3d as o3d, cv2
from scipy.spatial.transform import Rotation
from wall_state import effective, Wall
S = sys.argv[1]; B = "out/mesh3d/bkred_1102/"; fr = json.load(open(B + "final/frame.json", encoding="utf-8")); Rf = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
pc = o3d.io.read_point_cloud(B + "merged_photo_video.ply"); Pc = (np.asarray(pc.points) - fr["plane_point_world"]) @ Rf.T * fr["cm_per_unit"] - fr["origin_offset_cm"]; Cc = (np.asarray(pc.colors) * 255).astype(int)
P = effective(); Wl = Wall(); K = 5121; X, f = Wl.placed(K, "R", P["xforms"][str(K)]); fv, v = Wl.visible(X, f)
lo, hi = X[v, :2].min(0) - 15, X[v, :2].max(0) + 15; m = (Pc[:, :2] > lo).all(1) & (Pc[:, :2] < hi).all(1); A, C = Pc[m], Cc[m]
yel = (C[:, 0] > 150) & (C[:, 1] > 120) & (C[:, 2] < 110) & (C[:, 0] - C[:, 2] > 70); hw = A[:, 2] - Wl.wz(A[:, :2]); T_ = A[yel & (hw > 0.8)]
H85 = np.array([-20.9, -35.2]); T_ = T_[np.linalg.norm(T_[:, :2] - H85, axis=1) > 9]      # 아래 작은 노랑 H085 빼기
lab = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(T_)).cluster_dbscan(2.0, 10)); big = np.bincount(lab[lab >= 0]).argmax(); T_ = T_[lab == big]; print("노란 볼륨 점", len(T_), "범위", np.ptp(T_[:, :2], 0).round(0))
tri = X[fv]; ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2; rg = np.random.default_rng(0); N = 40000; fi = rg.choice(len(fv), N, p=ar / ar.sum()); r1 = np.sqrt(rg.random(N)); r2 = rg.random(N); w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1); Sx = (tri[fi] * w[:, :, None]).sum(1)
src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Sx)); dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(T_)); Tm = np.eye(4)
ev0 = o3d.pipelines.registration.evaluate_registration(dst, src, 1.5, np.eye(4)); print(f"맞추기 전: 노란 점이 4번 겉면 1.5cm 안 {ev0.fitness:.2f}, 오차 {ev0.inlier_rmse:.2f}")
for d, sc in ((8, False), (5, True), (3, True), (2, True)):
    r = o3d.pipelines.registration.registration_icp(dst, src, d, np.linalg.inv(Tm), o3d.pipelines.registration.TransformationEstimationPointToPoint(sc), o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)); Tm = np.linalg.inv(r.transformation)
    print(f" ICP {d}cm 크기맞춤 {sc}: 겹침 {r.fitness:.2f} 오차 {r.inlier_rmse:.2f}")
ev1 = o3d.pipelines.registration.evaluate_registration(dst, src, 1.5, np.linalg.inv(Tm)); s = float(np.cbrt(np.linalg.det(Tm[:3, :3]))); Rr = Tm[:3, :3] / s; ang = np.degrees(np.linalg.norm(Rotation.from_matrix(Rr).as_rotvec()))
print(f"맞춘 뒤: 1.5cm 안 {ev1.fitness:.2f}, 오차 {ev1.inlier_rmse:.2f} | 크기 {s:.3f}배, 회전 {ang:.1f}°, 가운데 이동 {np.round(Tm[:3, :3] @ X[v].mean(0) + Tm[:3, 3] - X[v].mean(0), 1)}")
np.save(S + "/fit21_T.npy", Tm); np.save(S + "/fit21_dst.npy", T_)
