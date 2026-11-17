"""02.b벽: 처음 판과 복구판 정면도 비교. 면이 없는 곳은 자홍색. 출력 dbg_fill_compare.jpg + 빈 곳 비율."""
import glob, numpy as np, open3d as o3d, cv2

P = "out/mesh3d/b_mintorange_1102/final/parts/"; SC = 3.0
holds = sorted(glob.glob(P + "hold_0*.ply"))
box = None


def pts(path, n):
    m = o3d.io.read_triangle_mesh(path); s = m.sample_points_uniformly(n); return np.asarray(s.points), np.asarray(s.colors)


def front(files, name):
    global box
    X = []; C = []
    for f, n in files: a, b = pts(f, n); X.append(a); C.append(b)
    X = np.concatenate(X); C = np.concatenate(C)
    if box is None: box = (X.min(0)[:2] - 10, X.max(0)[:2] + 10)
    wh = np.ceil((box[1] - box[0]) * SC).astype(int); im = np.zeros((wh[1], wh[0], 3), np.uint8); im[:] = (255, 0, 255); hit = np.zeros((wh[1], wh[0]), bool)
    od = np.argsort(X[:, 2]); u = ((X[od, 0] - box[0][0]) * SC).astype(int); v = wh[1] - 1 - ((X[od, 1] - box[0][1]) * SC).astype(int)
    k = (u >= 0) & (u < wh[0]) & (v >= 0) & (v < wh[1]); im[v[k], u[k]] = (C[od][k][:, ::-1] * 255).astype(np.uint8); hit[v[k], u[k]] = True
    hit = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)   # 표본 틈(1px) 무시
    im[~hit] = (255, 0, 255); cv2.putText(im, name, (10, 34), 0, 1.0, (255, 255, 255), 2); return im, hit


H = [(h, 300_000) for h in holds]
a, ha = front([(P + "wall_lidar.ply", 6_000_000), (P + "wall_video_light.ply", 8_000_000)] + H, "before")
b, hb = front([(P + "wall_lidar_fill.ply", 6_000_000), (P + "wall_video_fill_light.ply", 8_000_000)] + H, "after (fill)")
# 벽 바깥 테두리 안쪽에서만 빈 곳 비율: 복구판 채워진 영역의 바깥 윤곽을 벽 범위로 본다
cnt, _ = cv2.findContours(hb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
reg = np.zeros(hb.shape, np.uint8); cv2.drawContours(reg, [max(cnt, key=cv2.contourArea)], -1, 1, -1); reg = reg.astype(bool)
px = 1 / SC ** 2 / 1e4
print(f"벽 범위 {reg.sum() * px:.2f} m2 | 빈 곳: 처음 {(reg & ~ha).sum() * px:.2f} m2 ({(reg & ~ha).sum() / reg.sum() * 100:.1f}%) → 복구 {(reg & ~hb).sum() * px:.2f} m2 ({(reg & ~hb).sum() / reg.sum() * 100:.1f}%)")
cv2.imwrite("out/mesh3d/b_mintorange_1102/dbg_fill_compare.jpg", np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 85])
