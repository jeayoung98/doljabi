"""02.b벽: 영상 메시가 조각난 원인 확인. 점이 어느 단계에서 얼마나 빠지는지 정면도로 그린다.
출력: out/mesh3d/b_mintorange_1102/dbg_holes.jpg (왼→오: 원래 점 / LiDAR 6cm 규칙 뒤 / 현재 메시), 수치는 화면에.
"""
import json, numpy as np, open3d as o3d, trimesh, cv2
from scipy.spatial import cKDTree

G = "1102암장/02.b벽 (민트-주황색 홀드 문제)/"; W = "out/mesh3d/b_mintorange_1102/"
fr = json.load(open(W + "final/frame.json")); o = np.array(fr["origin_lidar_m"]); B = np.array(fr["axes_rows_lidar"])
T = np.array(json.load(open(W + "lidar_fit_all.json"))["T_colmap_to_lidar3_m"])
to_wall = lambda X: (X - o) @ B.T * 100
s = trimesh.load(G + "Copy of 3.glb"); L = list(s.geometry.values())[0].copy(); L.apply_transform(s.graph.get(s.graph.nodes_geometry[0])[0])
Lw = to_wall(np.asarray(L.vertices)); Lmesh = trimesh.Trimesh(Lw, L.faces, process=False)
Ls = trimesh.sample.sample_surface(Lmesh, 2_000_000, seed=0)[0]; kL = cKDTree(Ls)
pc = o3d.io.read_point_cloud(W + "server_results/colmap_wall/dense/fused.ply")
P = to_wall(np.asarray(pc.points) @ T[:3, :3].T + T[:3, 3]); C = np.asarray(pc.colors)
d = kL.query(P, workers=-1)[0]
print("전체 점", len(P))
for th in [1, 2, 3, 6, 10, 15, 25, 50]: print(f"  LiDAR {th:>2}cm 안: {(d < th).mean() * 100:5.1f}%")
box = (Lw.min(0), Lw.max(0)); print("LiDAR 범위 cm", np.round(box[0]), np.round(box[1]))
inb = ((P[:, :2] > box[0][:2] - 20) & (P[:, :2] < box[1][:2] + 20)).all(1) & (d < 60)
print("LiDAR 범위 안(60cm 이내) 점", inb.sum(), " 그중 6cm 안", round((d[inb] < 6).mean() * 100, 1), "%")
# LiDAR 면 기준 부호 있는 거리(벽 밖 +)를 x 구간별로: 정합이 한쪽으로 기울었는지
nn = kL.query(P[inb], workers=-1)[1]; sd = (P[inb] - Ls[nn])[:, 2]
xs = P[inb][:, 0]
for a in np.arange(np.floor(xs.min() / 50) * 50, xs.max(), 50):
    k = (xs >= a) & (xs < a + 50)
    if k.sum() > 2000: print(f"  x {a:>5.0f}~{a + 50:<5.0f} 점 {k.sum():>8}  z 차이 중앙 {np.median(sd[k]):6.2f}cm  |d| 중앙 {np.median(d[inb][k]):5.2f}  6cm 안 {(d[inb][k] < 6).mean() * 100:5.1f}%")


def front(Pp, Cc, name):
    lo = np.array([box[0][0] - 20, box[0][1] - 20]); sc = 3.0   # px per cm
    wh = np.ceil((np.array([box[1][0], box[1][1]]) + 20 - lo) * sc).astype(int)
    im = np.full((wh[1], wh[0], 3), 40, np.uint8); od = np.argsort(Pp[:, 2])
    u = ((Pp[od, 0] - lo[0]) * sc).astype(int); v = wh[1] - 1 - ((Pp[od, 1] - lo[1]) * sc).astype(int)
    k = (u >= 0) & (u < wh[0]) & (v >= 0) & (v < wh[1]); im[v[k], u[k]] = (Cc[od][k][:, ::-1] * 255).astype(np.uint8)
    cv2.putText(im, name, (10, 30), 0, 0.9, (255, 255, 255), 2); return im


a = front(P[inb], C[inb], "all points near LiDAR (<60cm)")
k6 = inb & (d < 6); b = front(P[k6], C[k6], "kept by 6cm rule")
m = o3d.io.read_triangle_mesh(W + "final/parts/wall_video.ply"); mp = m.sample_points_uniformly(3_000_000)
c = front(np.asarray(mp.points), np.asarray(mp.colors), "current wall_video mesh")
cv2.imwrite(W + "dbg_holes.jpg", np.hstack([a, b, c]), [cv2.IMWRITE_JPEG_QUALITY, 85])
np.savez_compressed(W + "dbg_holes_d.npz", d=d.astype(np.float32))
print("saved", W + "dbg_holes.jpg")
