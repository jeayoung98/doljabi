"""여러 면으로 꺾인 벽용 회전 GIF: 점구름 → Poisson 표면 복원(진짜 3D 메시) → 숨긴 창에 그려 캡처.
make_wall_gif.py 는 정면 판 하나로 펼치는 방식이라, 크게 꺾인 다른 벽면은 잘려 나간다.
"""
import argparse, os
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from hold_relief import qvec2rot

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True); ap.add_argument("--sparse-txt", required=True, help="화면 위쪽·정면 방향을 정할 카메라")
ap.add_argument("--cm-per-unit", type=float, required=True); ap.add_argument("--voxel-cm", type=float, default=0.7)
ap.add_argument("--depth", type=int, default=10); ap.add_argument("--trim", type=float, default=0.06, help="밀도 하위 몇 %를 잘라낼지 (구멍 위로 부푼 막 제거)")
ap.add_argument("--frames", type=int, default=36); ap.add_argument("--yaw", type=float, default=35); ap.add_argument("--zoom", type=float, default=0.7)
ap.add_argument("--yaw-offset", type=float, default=0, help="왕복 회전의 가운데 각도 (+ 면 오른쪽 벽이 더 보임)")
ap.add_argument("--fill-cm", type=float, default=2.0, help="실제 점에서 이만큼 떨어진 곳까지 표면을 남겨 빈 곳을 메움")
ap.add_argument("--size", default="640x600"); ap.add_argument("--title", default=""); ap.add_argument("--out", required=True)
ap.add_argument("--save-mesh", help="만든 메시를 .ply 로도 저장")
a = ap.parse_args()
K = a.cm_per_unit

pc = o3d.io.read_point_cloud(a.ply).voxel_down_sample(a.voxel_cm / K)
pc, _ = pc.remove_statistical_outlier(20, 2.0)
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")][::2]
cams = [(qvec2rot(np.array(l.split()[1:5], float)), np.array(l.split()[5:8], float)) for l in L]
cam_c = np.mean([-R.T @ t for R, t in cams], 0)
fwd = np.mean([R[2] for R, _ in cams], 0); fwd /= np.linalg.norm(fwd)          # 카메라가 보는 방향
up = np.mean([-R[1] for R, _ in cams], 0); up -= (up @ fwd) * fwd; up /= np.linalg.norm(up)
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3.0 / K, max_nn=40))
pc.orient_normals_towards_camera_location(cam_c)
print("points", len(pc.points))

mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=a.depth, linear_fit=True)
dens = np.asarray(dens)
mesh.remove_vertices_by_mask(dens < np.quantile(dens, a.trim))
mesh = mesh.crop(pc.get_axis_aligned_bounding_box())
# 점에서 fill-cm 넘게 떨어진 부푼 막 제거. 그 안쪽의 빈 곳은 Poisson 표면을 남기고 색만 주변 점 평균으로 칠한다
from scipy.spatial import cKDTree
tree = cKDTree(np.asarray(pc.points)); PCc = np.asarray(pc.colors)
dist, _ = tree.query(np.asarray(mesh.vertices), workers=-1)
mesh.remove_vertices_by_mask(dist > a.fill_cm / K)
V = np.asarray(mesh.vertices); dist, _ = tree.query(V, workers=-1)
far = dist > 1.0 / K                                      # 실제 점이 없는 자리 = 메운 곳
if far.any():
    dd, ii = tree.query(V[far], k=24, workers=-1)
    w = 1.0 / np.maximum(dd, 1e-6)
    VC = np.asarray(mesh.vertex_colors).copy()
    VC[far] = (PCc[ii] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    mesh.vertex_colors = o3d.utility.Vector3dVector(VC)
print("filled vertices %.1f%%" % (100 * far.mean()))
# 가장자리에 흩어진 작은 조각 제거 (가장 큰 덩어리의 2% 미만)
tc, nt, _ = mesh.cluster_connected_triangles(); tc, nt = np.asarray(tc), np.asarray(nt)
mesh.remove_triangles_by_mask(nt[tc] < 0.02 * nt.max())
mesh.remove_unreferenced_vertices(); mesh.compute_vertex_normals()
print("mesh verts", len(mesh.vertices), "tris", len(mesh.triangles))
if a.save_mesh: o3d.io.write_triangle_mesh(a.save_mesh, mesh)

Wd, Hd = map(int, a.size.split("x"))
vis = o3d.visualization.Visualizer(); vis.create_window(visible=False, width=Wd, height=Hd)
vis.add_geometry(mesh)
opt = vis.get_render_option(); opt.background_color = np.array([0.96, 0.96, 0.95]); opt.mesh_show_back_face = True
vc = vis.get_view_control(); ctr = mesh.get_axis_aligned_bounding_box().get_center()
right = np.cross(fwd, up)
try: font = ImageFont.truetype("malgun.ttf", 18)
except OSError: font = ImageFont.load_default()
frames = []
for k in range(a.frames):
    yaw = np.radians(a.yaw_offset + a.yaw * np.sin(2 * np.pi * k / a.frames))
    front = -fwd * np.cos(yaw) + right * np.sin(yaw) + up * 0.12          # 카메라 쪽에서 벽을 보는 방향
    vc.set_lookat(ctr); vc.set_up(up); vc.set_front(front); vc.set_zoom(a.zoom)
    vis.poll_events(); vis.update_renderer()
    im = Image.fromarray((np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8))
    if a.title: ImageDraw.Draw(im).text((12, 10), a.title, fill=(40, 40, 40), font=font)
    frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=200))
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
print("saved", a.out, round(os.path.getsize(a.out) / 2**20, 2), "MB")
