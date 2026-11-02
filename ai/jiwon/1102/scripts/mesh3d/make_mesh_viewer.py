"""점구름 → 벽 정면 격자(높이맵) → 빈 칸을 주변 색·높이로 메운 표면 → 한 파일짜리 wall3d_mesh.html.

벽은 정면에서 보면 '판 + 튀어나온 면'이라 높이맵으로 다룰 수 있다 (홀드 밑면 같은 안쪽은 못 그림).
- 격자 칸마다 점의 평균 높이·색. 사진에 안 찍힌 칸 = 구멍.
- 벽 바깥 경계 안쪽의 구멍만 cv2.inpaint 로 주변 값으로 채운다 (바깥 허공은 그대로 비움).
- 높이 PNG(R,G = 높이 16bit, B = 홀드 번호, A = 벽 영역) + 색 JPEG 를 HTML 안에 넣는다.
"""
import argparse, base64, json, os
import numpy as np
import cv2
import open3d as o3d
from scipy import ndimage
from hold_relief import qvec2rot

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True); ap.add_argument("--sparse-txt", required=True); ap.add_argument("--seg", required=True)
ap.add_argument("--cm-per-unit", type=float, required=True); ap.add_argument("--cell-cm", type=float, default=0.5)
ap.add_argument("--close-cm", type=float, default=12, help="이 크기보다 작은 틈까지만 벽 영역으로 보고 메움")
ap.add_argument("--template", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
K, cell = a.cm_per_unit, a.cell_cm

pc = o3d.io.read_point_cloud(a.ply).voxel_down_sample(cell * 0.6 / K)
pc, _ = pc.remove_statistical_outlier(20, 2.0)
P, C = np.asarray(pc.points), np.asarray(pc.colors)
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")][::2]
cams = [(qvec2rot(np.array(l.split()[1:5], float)), np.array(l.split()[5:8], float)) for l in L]
cam_c = np.mean([-R.T @ t for R, t in cams], 0)
pm, inl = pc.segment_plane(1.0 / K, 3, 3000)
n = np.array(pm[:3]); n /= np.linalg.norm(n); c0 = P[inl].mean(0)
if (cam_c - c0) @ n < 0: n = -n
up = np.mean([-R[1] for R, _ in cams], 0); up -= (up @ n) * n; up /= np.linalg.norm(up)
rt = np.cross(up, n)
def to_cm(X): return np.stack([(X - c0) @ rt, (X - c0) @ up, (X - c0) @ n], -1) * K
Q = to_cm(P)
keep = (Q[:, 2] > -40) & (Q[:, 2] < 120); Q, C = Q[keep], C[keep]

x0, y1 = np.percentile(Q[:, 0], 0.2), np.percentile(Q[:, 1], 99.8)
x1, y0 = np.percentile(Q[:, 0], 99.8), np.percentile(Q[:, 1], 0.2)
W, H = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
i = ((Q[:, 0] - x0) / cell).astype(int); j = ((y1 - Q[:, 1]) / cell).astype(int)
ok = (i >= 0) & (i < W) & (j >= 0) & (j < H); i, j, Q, C = i[ok], j[ok], Q[ok], C[ok]
idx = j * W + i
cnt = np.bincount(idx, minlength=W * H).reshape(H, W)
zs = np.bincount(idx, Q[:, 2], minlength=W * H).reshape(H, W)
cols = np.stack([np.bincount(idx, C[:, k], minlength=W * H).reshape(H, W) for k in range(3)], -1)
seen = cnt > 0
z = np.where(seen, zs / np.maximum(cnt, 1), 0).astype(np.float32)
img = (np.where(seen[..., None], cols / np.maximum(cnt, 1)[..., None], 0) * 255).astype(np.uint8)

# 벽 영역 = 찍힌 칸을 close 해서 작은 틈을 잇고, 안쪽 구멍을 채운 가장 큰 덩어리
r = max(1, int(a.close_cm / cell / 2))
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
region = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
region = ndimage.binary_fill_holes(region)
lab, nl = ndimage.label(region)
if nl > 1: region = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
hole = (region & ~seen).astype(np.uint8)
print("grid", W, H, "seen %.1f%%" % (100 * seen[region].mean()), "filled cells", int(hole.sum()))

img = cv2.inpaint(img[..., ::-1].copy(), hole, 6, cv2.INPAINT_TELEA)[..., ::-1]
z = cv2.inpaint(z, hole, 6, cv2.INPAINT_TELEA)
z = np.where(region, cv2.medianBlur(z, 3), 0)

# 확정 홀드 번호 칸
D = np.load(os.path.join(a.seg, "lift_points.npz"))
holds = json.load(open(os.path.join(a.seg, "holds_final.json"), encoding="utf-8"))
shape = {s["id"]: s for s in json.load(open(os.path.join(a.seg, "shape", "shape_summary.json"), encoding="utf-8"))}
hl = np.zeros((H, W), np.uint8); meta = []
for kk, h in enumerate(holds, 1):
    X = to_cm(D["P"][D["idx_" + h["id"]]])
    hi = ((X[:, 0] - x0) / cell).astype(int); hj = ((y1 - X[:, 1]) / cell).astype(int)
    m = (hi >= 0) & (hi < W) & (hj >= 0) & (hj < H)
    t = np.zeros((H, W), np.uint8); t[hj[m], hi[m]] = 1
    hl[cv2.morphologyEx(t, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0] = kk
    s = shape.get(h["id"], {})
    meta.append(dict(id=h["id"], color=h["color"], center=X.mean(0).round(1).tolist(),
                     width_cm=s.get("width_cm"), height_cm=s.get("height_cm"), protrusion_cm=s.get("protrusion_max_cm")))

zmin = -40.0
zq = np.clip(np.round((z - zmin) * 100), 0, 65535).astype(np.uint16)          # 0.01cm 단위
rgba = np.dstack([(zq >> 8).astype(np.uint8), (zq & 255).astype(np.uint8), hl, (region * 255).astype(np.uint8)])
png = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))[1].tobytes()
jpg = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
data = dict(W=W, H=H, cell=cell, x0=round(float(x0), 2), y1=round(float(y1), 2), zmin=zmin, holds=meta,
            filled_pct=round(100 * float(hole.sum()) / float(region.sum()), 1),
            depth="data:image/png;base64," + base64.b64encode(png).decode(),
            color="data:image/jpeg;base64," + base64.b64encode(jpg).decode())
html = open(a.template, encoding="utf-8").read().replace("/*DATA*/null", json.dumps(data))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open(a.out, "w", encoding="utf-8").write(html)
print("wrote", a.out, round(len(html) / 2**20, 1), "MB", "filled %", data["filled_pct"])
