"""두 번째 복원(B, 예: 영상)을 첫 번째(A, 예: 사진) 좌표로 옮겨 합친다. A 에 없는 곳만 B 점으로 채운다.
변환은 scale_between.py --save 로 만든 npz (X_A = s R X_B + t).
사용: python merge_clouds.py --a A/dense/fused.ply --b B/dense/fused.ply --T b_to_a.npz --cm-per-unit 45.19 --out merged.ply
"""
import argparse
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--T", required=True)
ap.add_argument("--cm-per-unit", type=float, required=True, help="A 의 cm 배율")
ap.add_argument("--gap-cm", type=float, default=1.5, help="A 점에서 이보다 멀면 'A 에 없는 곳'")
ap.add_argument("--out", required=True)
a = ap.parse_args()
T = np.load(a.T); s, R, t = float(T["s"]), T["R"], T["t"]
A = o3d.io.read_point_cloud(a.a); B = o3d.io.read_point_cloud(a.b)
PA, CA = np.asarray(A.points), np.asarray(A.colors)
PB = np.asarray(B.points) @ (s * R).T + t; CB = np.asarray(B.colors)
d, _ = cKDTree(PA).query(PB, distance_upper_bound=a.gap_cm / a.cm_per_unit, workers=-1)
add = ~np.isfinite(d)
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([PA, PB[add]])))
pc.colors = o3d.utility.Vector3dVector(np.vstack([CA, CB[add]]))
o3d.io.write_point_cloud(a.out, pc)
print("A", len(PA), "B", len(PB), "added from B", int(add.sum()), "->", a.out)
