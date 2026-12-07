"""02.b벽 벽면 복구판. 확정한 홀드 11개(parts/hold_*.ply)와 좌표는 그대로 두고 벽면만 다시 만든다.
조각난 이유: 영상 메시는 실제 점에서 0.8cm 넘는 면을 지우고, LiDAR 는 영상 점 3cm 안을 지워서 점이 드문 곳은 둘 다 비었음.
복구: (1) 영상 메시는 점에서 TRIM_FILL(기본 3cm) 안까지 남김 (2) LiDAR 는 '남은 영상 메시'에서 2cm 안만 지움.
기준이 되는 처음 판(11/10, 0.8cm)은 final_v2_strict_1110/ 에 보관해 두고 거기서 읽는다.
출력: 기본은 final/parts/*_fill*.ply (보기용). APPLY=1 이면 전달용 파일을 새 기준으로 다시 쓴다:
      final/parts/hold_001~011.ply, wall_video.ply, wall_video_light.ply, wall_lidar.ply, final/wall_cm_full.ply, sim_export/holds_wall_cm.json(n_tris)
"""
import json, os, glob, numpy as np, open3d as o3d, trimesh
from scipy.spatial import cKDTree

G = "1102암장/02.b벽 (민트-주황색 홀드 문제)/"; W = "out/mesh3d/b_mintorange_1102/"; OUT = W + "final/parts/"; REF = W + "final_v2_strict_1110/parts/"; APPLY = os.environ.get("APPLY") == "1"
VOX, NRAD, DEPTH = 0.25, 1.0, 12                      # build_b_wall.py 와 같게 (홀드 면이 그대로 겹치도록)
TRIM_FILL = float(os.environ.get("TRIM_FILL", 3.0)); LIDAR_GAP = 2.0; NT = 1_000_000
fr = json.load(open(W + "final/frame.json")); o = np.array(fr["origin_lidar_m"]); B = np.array(fr["axes_rows_lidar"])
T = np.array(json.load(open(W + "lidar_fit_all.json"))["T_colmap_to_lidar3_m"])
to_wall = lambda X: (X - o) @ B.T * 100


def qrot(q):
    w_, x_, y_, z_ = q
    return np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)],
                     [2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)],
                     [2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)]])


def area(V, F): return float(np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum() / 2) / 1e4   # m2


s = trimesh.load(G + "Copy of 3.glb"); L = list(s.geometry.values())[0].copy(); L.apply_transform(s.graph.get(s.graph.nodes_geometry[0])[0])
Lw = to_wall(np.asarray(L.vertices)); Lmesh = trimesh.Trimesh(Lw, L.faces, process=False)
Ls = trimesh.sample.sample_surface(Lmesh, 2_000_000, seed=0)[0]; kL = cKDTree(Ls)
try: Lc = np.asarray(L.visual.to_color().vertex_colors)[:, :3] / 255.0
except Exception: Lc = np.full((len(Lw), 3), .6)

pc = o3d.io.read_point_cloud(W + "server_results/colmap_wall/dense/fused.ply"); pc, _ = pc.remove_statistical_outlier(20, 2.0)
P = to_wall(np.asarray(pc.points) @ T[:3, :3].T + T[:3, 3]); C = np.asarray(pc.colors)
ok = kL.query(P, workers=-1)[0] < 6.0; P, C = P[ok], C[ok]
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pc.colors = o3d.utility.Vector3dVector(C)
pc = pc.voxel_down_sample(VOX); pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=NRAD, max_nn=30))
camc = []
for l in [l for l in open(W + "server_results/colmap_wall/sparse_txt/images.txt") if not l.startswith("#")][::2]:
    t = l.split(); R = qrot(np.array(t[1:5], float)); tt = np.array(t[5:8], float); camc.append(T[:3, :3] @ (-R.T @ tt) + T[:3, 3])
camc = to_wall(np.array(camc)); Pv = np.asarray(pc.points); Nv = np.asarray(pc.normals)
cc = camc[cKDTree(camc).query(Pv)[1]]; flip = ((cc - Pv) * Nv).sum(1) < 0; Nv[flip] *= -1; pc.normals = o3d.utility.Vector3dVector(Nv)
print("영상 점", len(Pv), flush=True)
mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=DEPTH)
kP = cKDTree(Pv); V0 = np.asarray(mesh.vertices); dv = kP.query(V0, workers=-1)[0]
print("Poisson 정점", len(V0), " 0.8cm 안", round((dv < 0.8).mean() * 100, 1), "% ", TRIM_FILL, "cm 안", round((dv < TRIM_FILL).mean() * 100, 1), "%", flush=True)
mesh.remove_vertices_by_mask(dv > TRIM_FILL); mesh.remove_unreferenced_vertices()
tri, cnt, _ = mesh.cluster_connected_triangles(); tri = np.asarray(tri); cnt = np.asarray(cnt)
mesh.remove_triangles_by_mask(cnt[tri] < 2000); mesh.remove_unreferenced_vertices()
V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)

# 확정 홀드 면 빼기 (같은 Poisson 이라 정점이 그대로 겹침. 안 겹치면 거리로)
HP = sorted(glob.glob(REF + "hold_0*.ply")); HM = [o3d.io.read_triangle_mesh(p) for p in HP]
HVs = [np.asarray(m.vertices) for m in HM]; HV = np.concatenate(HVs); hlab = np.concatenate([np.full(len(v), i) for i, v in enumerate(HVs)])
dh, ih = cKDTree(HV).query(V, workers=-1)
old = o3d.io.read_triangle_mesh(REF + "wall_video.ply"); OV = np.asarray(old.vertices); OF = np.asarray(old.triangles)
same = (cKDTree(V).query(OV[::50], workers=-1)[0] < 1e-3).mean(); tol = 1e-3 if same > 0.98 else 0.3
print("예전 벽 정점이 새 메시에 그대로 있는 비율", round(float(same), 4), "→ 홀드 판정 거리", tol)
Cv = np.asarray(pc.colors)[kP.query(V, workers=-1)[1]]
# 면 나누기: 예전 홀드 면 / 예전 벽 면 / 새로 생긴 면. 새 면 덩어리가 한 홀드의 정점에만 닿고 벽 정점엔 안 닿으면
# 그 홀드 안쪽 구멍이므로 그 홀드에 넣는다 (홀드 윤곽·크기는 그대로). 나머지 새 면은 벽.
vh = np.where(dh < tol, hlab[ih], -1); fh = vh[F]
f_hold = np.where((fh[:, 0] >= 0) & (fh[:, 0] == fh[:, 1]) & (fh[:, 1] == fh[:, 2]), fh[:, 0], -1)
purewall = (cKDTree(OV).query(V, workers=-1)[0] < tol) & (vh < 0)
newf = np.where((f_hold < 0) & ~((cKDTree(OV).query(V, workers=-1)[0] < tol)[F].all(1)))[0]
sub = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F[newf]))
cl = np.asarray(sub.cluster_connected_triangles()[0]); nc = cl.max() + 1
touch_wall = np.bincount(cl, weights=purewall[F[newf]].any(1), minlength=nc) > 0
touch = np.stack([np.bincount(cl, weights=(fh[newf] == i).any(1), minlength=nc) > 0 for i in range(len(HVs))], 1)
for c in np.where(~touch_wall & (touch.sum(1) == 1))[0]:
    i = int(np.argmax(touch[c])); ff = newf[cl == c]; X = V[np.unique(F[ff])]
    if (X >= HVs[i].min(0) - 0.5).all() and (X <= HVs[i].max(0) + 0.5).all(): f_hold[ff] = i
for i, p in enumerate(HP):
    Fi = F[f_hold == i]; u = np.unique(Fi); mp_ = -np.ones(len(V), int); mp_[u] = np.arange(len(u))
    hm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V[u]), o3d.utility.Vector3iVector(mp_[Fi])); hm.vertex_colors = o3d.utility.Vector3dVector(np.clip(Cv[u], 0, 1))
    hm.compute_vertex_normals(); o3d.io.write_triangle_mesh(OUT + (os.path.basename(p) if APPLY else os.path.basename(p).replace("hold_", "hold_fill_")), hm, write_ascii=False)
    a0 = area(HVs[i], np.asarray(HM[i].triangles)) * 1e4; a1 = area(V, Fi) * 1e4
    print(f"  {os.path.basename(p)}: 면 {len(HM[i].triangles)} → {len(Fi)}, 넓이 {a0:.0f} → {a1:.0f} cm2 (+{(a1 / a0 - 1) * 100:.0f}%), 범위 변화 최대 {np.abs(np.r_[V[u].min(0) - HVs[i].min(0), V[u].max(0) - HVs[i].max(0)]).max():.2f} cm", flush=True)
Fall = F.copy(); ntris = [int((f_hold == i).sum()) for i in range(len(HP))]; F = F[f_hold < 0]
print(f"영상 벽면 넓이: 예전 {area(OV, OF):.2f} m2 → 복구 {area(V, F):.2f} m2  (삼각형 {len(OF)} → {len(F)})", flush=True)

used = np.unique(F); mp = -np.ones(len(V), int); mp[used] = np.arange(len(used))
wm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V[used]), o3d.utility.Vector3iVector(mp[F])); wm.vertex_colors = o3d.utility.Vector3dVector(np.clip(Cv[used], 0, 1))
kV = cKDTree(np.concatenate([V[used], HV]))                       # LiDAR 는 '실제로 남은 영상 면·홀드' 가까이만 뺀다
cen = Lw[L.faces].mean(1); keep = kV.query(cen, workers=-1)[0] > LIDAR_GAP
oldL = o3d.io.read_triangle_mesh(REF + "wall_lidar.ply")
print(f"LiDAR 넓이: 예전 {area(np.asarray(oldL.vertices), np.asarray(oldL.triangles)):.2f} m2 → 복구 {area(Lw, L.faces[keep]):.2f} m2", flush=True)
Fl = L.faces[keep]; ul = np.unique(Fl); ml = -np.ones(len(Lw), int); ml[ul] = np.arange(len(ul))
lm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Lw[ul]), o3d.utility.Vector3iVector(ml[Fl])); lm.vertex_colors = o3d.utility.Vector3dVector(np.clip(Lc[ul], 0, 1))
lm.compute_vertex_normals()
nv, nl = ("wall_video_light.ply", "wall_lidar.ply") if APPLY else ("wall_video_fill_light.ply", "wall_lidar_fill.ply")
if APPLY:
    wm.compute_vertex_normals(); o3d.io.write_triangle_mesh(OUT + "wall_video.ply", wm, write_ascii=False)          # 원래 해상도 벽면 (홀드 제외)
    ua = np.unique(Fall); ma = -np.ones(len(V), int); ma[ua] = np.arange(len(ua))                                    # 벽 전체 한 파일: 영상(홀드 포함) + LiDAR
    full = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.concatenate([V[ua], Lw[ul]])), o3d.utility.Vector3iVector(np.concatenate([ma[Fall], ml[Fl] + len(ua)])))
    full.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.concatenate([Cv[ua], Lc[ul]]), 0, 1)); full.compute_vertex_normals()
    o3d.io.write_triangle_mesh(W + "final/wall_cm_full.ply", full, write_ascii=False)
    print("wall_cm_full 삼각형", len(full.triangles), " wall_video 삼각형", len(wm.triangles), flush=True)
    hj = W + "final/sim_export/holds_wall_cm.json"; J = json.load(open(hj, encoding="utf-8"))
    for h in J["holds"]: h["n_tris"] = ntris[h["num"] - 1]
    J["mesh_rule"] = "영상 메시는 실제 점에서 %.1fcm 안의 면까지 남김(d·e벽과 같은 기준). 홀드 윤곽·크기 값은 11/10 판과 같고 안쪽 구멍만 메움. 11/10 판(0.8cm)은 final_v2_strict_1110/" % TRIM_FILL
    json.dump(J, open(hj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if len(wm.triangles) > NT: wm = wm.simplify_quadric_decimation(NT)
wm.compute_vertex_normals(); o3d.io.write_triangle_mesh(OUT + nv, wm, write_ascii=False)
o3d.io.write_triangle_mesh(OUT + nl, lm, write_ascii=False)
if APPLY:
    for f in glob.glob(OUT + "*_fill*.ply"): os.remove(f)                                                           # 보기용 임시 파일은 같은 내용이라 지움
    json.dump(sorted(f for f in os.listdir(OUT) if f != "index.json") + ["index.json"], open(OUT + "index.json", "w"))
print("saved", OUT + nv, OUT + nl)
