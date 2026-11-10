"""벽 3D 표면(빈 곳 메움)을 좌우로 돌려 보는 GIF. 노트북에서 Open3D 오프스크린 렌더러로 그린다.
make_mesh_viewer.py 와 같은 방식: 벽 정면 격자 높이맵 → 구멍 inpaint → 격자 삼각형 메시.
"""
import argparse, os, sys
import numpy as np
import cv2
import open3d as o3d
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFont
from hold_relief import qvec2rot

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True); ap.add_argument("--sparse-txt", required=True)
ap.add_argument("--cm-per-unit", type=float, required=True); ap.add_argument("--cell-cm", type=float, default=0.8)
ap.add_argument("--frames", type=int, default=48); ap.add_argument("--yaw", type=float, default=35)
ap.add_argument("--size", default="560x720"); ap.add_argument("--title", default="")
ap.add_argument("--zoom", type=float, default=0.62, help="클수록 멀리서 봄")
ap.add_argument("--out", required=True)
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
Q = np.stack([(P - c0) @ rt, (P - c0) @ up, (P - c0) @ n], -1) * K
keep = (Q[:, 2] > -40) & (Q[:, 2] < 120); Q, C = Q[keep], C[keep]

x0, x1 = np.percentile(Q[:, 0], [0.2, 99.8]); y0, y1 = np.percentile(Q[:, 1], [0.2, 99.8])
W, H = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
i = ((Q[:, 0] - x0) / cell).astype(int); j = ((y1 - Q[:, 1]) / cell).astype(int)
ok = (i >= 0) & (i < W) & (j >= 0) & (j < H); i, j, Q, C = i[ok], j[ok], Q[ok], C[ok]
idx = j * W + i
cnt = np.bincount(idx, minlength=W * H).reshape(H, W); seen = cnt > 0
z = np.where(seen, np.bincount(idx, Q[:, 2], minlength=W * H).reshape(H, W) / np.maximum(cnt, 1), 0).astype(np.float32)
img = np.stack([np.bincount(idx, C[:, k], minlength=W * H).reshape(H, W) for k in range(3)], -1)
img = (np.where(seen[..., None], img / np.maximum(cnt, 1)[..., None], 0) * 255).astype(np.uint8)
r = max(1, int(12 / cell / 2))
region = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
region = ndimage.binary_fill_holes(region)
lab, nl = ndimage.label(region)
if nl > 1: region = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
hole = (region & ~seen).astype(np.uint8)
img = cv2.inpaint(img[..., ::-1].copy(), hole, 6, cv2.INPAINT_TELEA)[..., ::-1]
z = cv2.medianBlur(cv2.inpaint(z, hole, 6, cv2.INPAINT_TELEA), 3)
print("grid", W, H, "filled %.1f%%" % (100 * hole.sum() / region.sum()))

jj, ii = np.mgrid[0:H, 0:W]
V = np.stack([x0 + (ii + .5) * cell, y1 - (jj + .5) * cell, z], -1).reshape(-1, 3)
a_, b_, c_ = (jj * W + ii)[:-1, :-1], (jj * W + ii)[:-1, 1:], (jj * W + ii)[1:, :-1]
d_ = (jj * W + ii)[1:, 1:]
q = region[:-1, :-1] & region[:-1, 1:] & region[1:, :-1] & region[1:, 1:]
T = np.concatenate([np.stack([a_[q], c_[q], b_[q]], -1), np.stack([b_[q], c_[q], d_[q]], -1)])
mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T))
mesh.vertex_colors = o3d.utility.Vector3dVector((img.reshape(-1, 3) / 255.0) ** 2.2)   # 렌더러는 선형 색
mesh.remove_unreferenced_vertices(); mesh.compute_vertex_normals()

Wd, Hd = map(int, a.size.split("x"))
mesh.vertex_colors = o3d.utility.Vector3dVector((np.asarray(mesh.vertex_colors)) ** (1 / 2.2))   # 기본 Visualizer 는 sRGB 그대로
vis = o3d.visualization.Visualizer()                 # 숨긴 창에 그려서 캡처 (오프스크린 렌더러는 검은 화면이 섞여 나옴)
vis.create_window(visible=False, width=Wd, height=Hd)
vis.add_geometry(mesh)
opt = vis.get_render_option(); opt.background_color = np.array([0.96, 0.96, 0.95]); opt.mesh_show_back_face = True
vc = vis.get_view_control()
ctr = mesh.get_axis_aligned_bounding_box().get_center()      # 실제로 채워진 벽의 가운데
frames = []
try: font = ImageFont.truetype("malgun.ttf", 18)
except OSError: font = ImageFont.load_default()
for k in range(a.frames):
    yaw = np.radians(a.yaw) * np.sin(2 * np.pi * k / a.frames)          # 좌우로 천천히 왕복
    vc.set_lookat(ctr); vc.set_up([0, 1, 0]); vc.set_front([np.sin(yaw), 0.12, np.cos(yaw)]); vc.set_zoom(a.zoom)
    vis.poll_events(); vis.update_renderer()
    arr = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
    im = Image.fromarray(arr)
    if a.title:
        ImageDraw.Draw(im).text((12, 10), a.title, fill=(40, 40, 40), font=font)
    frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=200))
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
print("saved", a.out, round(os.path.getsize(a.out) / 2**20, 2), "MB")
