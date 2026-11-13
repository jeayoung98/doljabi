"""02.b벽: 촬영이 벽을 얼마나 덮었는지. 벽 좌표(cm)에서 카메라 위치·거리, 벽 구역별 점 밀도와 그 점을 본 사진 수.
출력: 수치 + out/mesh3d/b_mintorange_1102/dbg_capture.jpg (정면도: 점 밀도, 카메라 위치)
"""
import json, numpy as np, open3d as o3d, trimesh, cv2
from scipy.spatial import cKDTree

G = "1102암장/02.b벽 (민트-주황색 홀드 문제)/"; W = "out/mesh3d/b_mintorange_1102/"
fr = json.load(open(W + "final/frame.json")); o = np.array(fr["origin_lidar_m"]); B = np.array(fr["axes_rows_lidar"])
T = np.array(json.load(open(W + "lidar_fit_all.json"))["T_colmap_to_lidar3_m"]); to_wall = lambda X: (X - o) @ B.T * 100


def qrot(q):
    w_, x_, y_, z_ = q
    return np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)],
                     [2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)],
                     [2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)]])


cams = {}
for l in [l for l in open(W + "server_results/colmap_wall/sparse_txt/images.txt") if not l.startswith("#")][::2]:
    t = l.split(); R = qrot(np.array(t[1:5], float)); tt = np.array(t[5:8], float)
    c = to_wall((T[:3, :3] @ (-R.T @ tt) + T[:3, 3])[None])[0]; look = B @ (T[:3, :3] @ R.T[:, 2]); look /= np.linalg.norm(look)
    cams.setdefault(t[-1].split("/")[0], []).append(np.r_[c, look])
for k, v in cams.items():
    v = np.array(v); ang = np.degrees(np.arccos(np.clip(-v[:, 5], -1, 1)))      # 벽 정면(-z)과 보는 방향 사이 각
    print(f"{k:10s} {len(v):3d}장  x {v[:, 0].min():6.0f}~{v[:, 0].max():6.0f}  y {v[:, 1].min():5.0f}~{v[:, 1].max():5.0f}  벽에서 거리 z 중앙 {np.median(v[:, 2]):5.0f}cm ({v[:, 2].min():.0f}~{v[:, 2].max():.0f})  정면에서 벗어난 각 중앙 {np.median(ang):4.0f}°")

s = trimesh.load(G + "Copy of 3.glb"); L = list(s.geometry.values())[0].copy(); L.apply_transform(s.graph.get(s.graph.nodes_geometry[0])[0])
Lw = to_wall(np.asarray(L.vertices)); Lm = trimesh.Trimesh(Lw, L.faces, process=False)
Ls = trimesh.sample.sample_surface(Lm, 400_000, seed=0)[0]; Ls = Ls[Ls[:, 1] > 30]
pc = o3d.io.read_point_cloud(W + "server_results/colmap_wall/dense/fused.ply"); P = to_wall(np.asarray(pc.points) @ T[:3, :3].T + T[:3, 3])
P = P[cKDTree(Ls).query(P, workers=-1, distance_upper_bound=8)[0] < 8]                       # 벽면 8cm 안 점만
g0 = Ls.min(0)[:2] - 5; CELL = 5.0; gs = np.ceil((Ls.max(0)[:2] + 5 - g0) / CELL).astype(int) + 1  # 정면 5cm 칸으로 점 수 세기
cntg = np.zeros(gs); gi = ((P[:, :2] - g0) / CELL).astype(int); ok = (gi >= 0).all(1) & (gi < gs).all(1); np.add.at(cntg, (gi[ok, 0], gi[ok, 1]), 1)
li = ((Ls[:, :2] - g0) / CELL).astype(int); n5 = cntg[li[:, 0], li[:, 1]] / CELL ** 2                 # 점/cm2
print("LiDAR 벽면(바닥 30cm 위) 표본", len(Ls))
for th, nm in [(0.05, "거의 없음(<0.05점/cm2)"), (1, "드묾(<1)"), (4, "보통(<4)")]: print(f"   {nm}: {(n5 < th).mean() * 100:.0f}%")
print(f"   촘촘(>=4점/cm2 = 점 간격 5mm 이하): {(n5 >= 4).mean() * 100:.0f}%   중앙값 {np.median(n5):.2f} 점/cm2")
for a in range(-300, 400, 100):
    k = (Ls[:, 0] >= a) & (Ls[:, 0] < a + 100)
    if k.sum() > 500: print(f"   x {a:>5}~{a + 100:<5}: 점 밀도 중앙 {np.median(n5[k]):6.2f} 점/cm2, 점 없는 면 {(n5[k] < 0.05).mean() * 100:3.0f}%")
lo = Lw.min(0)[:2] - 20; hi = Lw.max(0)[:2] + 20; SC = 2.0; wh = np.ceil((hi - lo) * SC).astype(int)
im = np.full((wh[1], wh[0], 3), 30, np.uint8); u = ((Ls[:, 0] - lo[0]) * SC).astype(int); v = wh[1] - 1 - ((Ls[:, 1] - lo[1]) * SC).astype(int)
col = cv2.applyColorMap((np.clip(np.log10(n5 + 0.01) + 2, 0, 3.3) / 3.3 * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
for uu, vv, cc in zip(u, v, col): cv2.circle(im, (int(uu), int(vv)), 2, cc.tolist(), -1)
for k, vv_ in cams.items():
    for c in np.array(vv_): cv2.circle(im, (int((c[0] - lo[0]) * SC), int(wh[1] - 1 - (c[1] - lo[1]) * SC)), 5, (255, 255, 255), 1)
cv2.putText(im, "point density on LiDAR wall (blue=none, red=dense), white rings = camera positions", (10, 28), 0, 0.7, (255, 255, 255), 2)
cv2.imwrite(W + "dbg_capture.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("saved", W + "dbg_capture.jpg")
