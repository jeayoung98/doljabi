"""02.b벽 최종 빌드: 영상 3D 3개(메인 v03~07, v00, v02) + LiDAR 3 → 벽 좌표(cm, y=중력 위) 메시·홀드·카메라.
좌표: x = 벽 정면에서 본 오른쪽, y = 위(실제 중력 반대, LiDAR 기준), z = 벽 밖(클라이머 쪽).
원점: x·z = LiDAR 벽 점들의 중앙, y = 바닥(매트 위).
영상이 덮는 구간은 영상 Poisson 메시(약 0.5~1cm), 나머지는 LiDAR 메시(삼각형 한 변 약 3.4cm).
"""
import json, os, numpy as np, open3d as o3d, trimesh, cv2
from scipy.spatial import cKDTree

G = "1102암장/02.b벽 (민트-주황색 홀드 문제)/"; W = "out/mesh3d/b_mintorange_1102/"
KEEP = {"holds_video": ["O1", "O2", "O3", "O4", "O5"], "holds_v00": ["O1", "O2", "O3", "O4"], "holds_v02": ["O1", "M1"]}
MODEL = {"holds_video": "colmap_video", "holds_v00": "colmap_video_v00", "holds_v02": "colmap_video_v02"}
PRE = {"holds_video": "V-", "holds_v00": "A-", "holds_v02": "B-"}
VOX, NRAD, DEPTH, TRIM = 0.25, 1.0, 12, 0.8     # cm. 처음 판(0.5, 2.0, 11, 1.2)은 홀드가 뭉개짐
MIN_H = 0.6                                       # 홀드 면 중 주변 벽면에서 이만큼도 안 나온 곳(테이프·가장자리)은 벽으로
OUT = W + "final/"; os.makedirs(OUT + "parts", exist_ok=True); os.makedirs(OUT + "sim_export", exist_ok=True)


def qrot(q):
    w_, x_, y_, z_ = q
    return np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)],
                     [2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)],
                     [2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)]])


def cams_of(model, T):
    out = []
    for l in [l for l in open(W + model + "/sparse_txt/images.txt") if not l.startswith("#")][::2]:
        t = l.split(); R = qrot(np.array(t[1:5], float)); tt = np.array(t[5:8], float)
        out.append((t[-1], int(t[8]), R, tt, T[:3, :3] @ (-R.T @ tt) + T[:3, 3]))
    return out


# ---- LiDAR 와 벽 좌표
s = trimesh.load(G + "Copy of 3.glb"); L = list(s.geometry.values())[0].copy(); L.apply_transform(s.graph.get(s.graph.nodes_geometry[0])[0])
Vl = np.asarray(L.vertices)
fn, ar = L.face_normals, L.area_faces; k = np.abs(fn[:, 1]) < 0.8
v = (fn[k] * ar[k, None]).sum(0); v[1] = 0; v /= np.linalg.norm(v); up = np.array([0, 1., 0])
Tm = np.array(json.load(open(W + "lidar_fit_video.json"))["T_colmap_to_lidar3_m"])
sub = json.load(open(W + "lidar_fit_subvideos.json"))
TL = {"holds_video": Tm, "holds_v00": np.array(sub["v00"]["T_colmap_to_lidar3_m"]), "holds_v02": np.array(sub["v02"]["T_colmap_to_lidar3_m"])}
# B_SRC=all: 벽 표면은 사진·영상 406장을 한 번에 복원한 colmap_all 하나로 만든다 (align_all_b.py 로 LiDAR 에 맞춤).
#            홀드 위치(씨앗 점)는 처음 확정한 11개의 lift 점 + holds_all 의 새 lift 점을 같이 쓴다.
SRC = os.environ.get("B_SRC", "video")
if SRC == "all":
    CLOUD = {"all": "server_results/colmap_wall"}; TL["all"] = np.array(json.load(open(W + "lidar_fit_all.json"))["T_colmap_to_lidar3_m"])
else: CLOUD = MODEL
IMGDIR = W + ("all_images/" if SRC == "all" else "vimages/")
wall_pts = Vl[Vl[:, 1] > Vl[:, 1].min() + 0.3]
cm_ = np.array([c[4] for c in cams_of("colmap_video", Tm)])
if np.median((cm_ - wall_pts.mean(0)) @ v) < 0: v = -v          # z 는 카메라(클라이머) 쪽
rt = np.cross(up, v); B = np.stack([rt, up, v])                 # 행 = 새 축 (x, y, z)
floor_y = np.percentile(Vl[Vl[:, 1] < Vl[:, 1].min() + 0.3][:, 1], 50)
o = rt * np.median(wall_pts @ rt) + v * np.median(wall_pts @ v) + up * floor_y


def to_wall(Xm): return (Xm - o) @ B.T * 100                    # LiDAR m → 벽 cm


# ---- 영상 점구름 3개 합치기 (벽 cm)
pts, cols = [], []
for hk, model in CLOUD.items():
    pc = o3d.io.read_point_cloud(W + model + "/dense/fused.ply"); pc, _ = pc.remove_statistical_outlier(20, 2.0)
    T = TL[hk]; X = np.asarray(pc.points) @ T[:3, :3].T + T[:3, 3]
    pts.append(to_wall(X)); cols.append(np.asarray(pc.colors))
P = np.concatenate(pts); C = np.concatenate(cols)
Lw = to_wall(Vl); Lmesh = trimesh.Trimesh(Lw, L.faces, process=False)
Ls = trimesh.sample.sample_surface(Lmesh, 2_000_000, seed=0)[0]; kL = cKDTree(Ls)
ok = kL.query(P)[0] < 6.0                                       # LiDAR 표면에서 6cm 넘게 떨어진 점(배경·잡음) 제거
P, C = P[ok], C[ok]
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pc.colors = o3d.utility.Vector3dVector(C)
pc = pc.voxel_down_sample(VOX)
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=NRAD, max_nn=30))
# 법선 방향: 점마다 가장 가까운 카메라 쪽 (오버행·홀드 아랫면도 바르게)
camc = []
for hk, model in CLOUD.items(): camc += [to_wall(c[4]) for c in cams_of(model, TL[hk])]
camc = np.array(camc); Pv = np.asarray(pc.points); Nv = np.asarray(pc.normals)
cc = camc[cKDTree(camc).query(Pv)[1]]; flip = ((cc - Pv) * Nv).sum(1) < 0; Nv[flip] *= -1
pc.normals = o3d.utility.Vector3dVector(Nv)
print("영상 점", len(pc.points), flush=True)
mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=DEPTH)
kP = cKDTree(Pv)
mesh.remove_vertices_by_mask(kP.query(np.asarray(mesh.vertices))[0] > TRIM)   # 실제 점에서 떨어진 면(지어낸 면) 제거
mesh.remove_unreferenced_vertices()
tri, cnt, _ = mesh.cluster_connected_triangles(); tri = np.asarray(tri); cnt = np.asarray(cnt)
mesh.remove_triangles_by_mask(cnt[tri] < 2000); mesh.remove_unreferenced_vertices()
V = np.asarray(mesh.vertices); Fv = np.asarray(mesh.triangles)
Cv = np.asarray(pc.colors)[kP.query(V)[1]]
print("영상 메시 정점", len(V), "삼각형", len(Fv), flush=True)

# ---- LiDAR 메시: 영상이 덮은 곳은 빼기
covered = kP.query(Lw[L.faces].mean(1))[0] < 3.0
Lkeep = L.faces[~covered]
try: Lc = np.asarray(L.visual.to_color().vertex_colors)[:, :3] / 255.0
except Exception: Lc = np.full((len(Lw), 3), .6)

# ---- 홀드
from scipy.ndimage import binary_fill_holes
NEW = []                                                        # holds_all: 합친 모델에서 다시 뽑은 홀드 (있으면 씨앗 보강)
if SRC == "all" and os.path.exists(W + "holds_all/lift_points.npz"):
    Dn = np.load(W + "holds_all/lift_points.npz")
    for h in json.load(open(W + "holds_all/lift.json", encoding="utf-8")):
        Y = to_wall(Dn["P"][Dn["idx_" + h["id"]]] @ TL["all"][:3, :3].T + TL["all"][:3, 3]); NEW.append((h["id"], h["color"], Y))
used_new = set()
holds = []; hold_face = np.full(len(Fv), -1)
for hk, ids in KEEP.items():
    D = np.load(W + hk + "/lift_points.npz"); T = TL[hk]
    lj = {h["id"]: h for h in json.load(open(W + hk + "/lift.json", encoding="utf-8"))}
    for hid in ids:
        X = to_wall(D["P"][D["idx_" + hid]] @ T[:3, :3].T + T[:3, 3])
        for nid, ncol, Y in NEW:                                # 같은 색, 중심 6cm 안 → 같은 홀드
            if ncol == lj[hid]["color"] and np.linalg.norm(Y.mean(0) - X.mean(0)) < 6: X = np.concatenate([X, Y]); used_new.add(nid)
        kt = cKDTree(X); near = kt.query(V)[0] < 1.0
        c0 = X.mean(0); dd, ii = kP.query(c0, k=400000, distance_upper_bound=45)
        ring = Pv[ii[np.isfinite(dd)]]; dh = kt.query(ring)[0]; ring = ring[(dh > 3) & (dh < 12)]
        if len(ring) > 50:                                      # 홀드 바깥 3~12cm 벽면으로 평면 → 돌출
            m = ring.mean(0); n = np.linalg.svd(ring - m)[2][2]; n = n if n[2] > 0 else -n
            prot = float(np.percentile((X - m) @ n, 98))
            # 홀드 영역 = 벽면에서 본 씨앗 점 윤곽(1cm 넓히고 안쪽 구멍 채움) 안 + 벽면보다 MIN_H 넘게 나온 면.
            # 씨앗 점이 빈 곳(초크로 하얀 부분 등)도 윤곽 안이면 홀드로 친다.
            a1 = np.cross([0, 1, 0], n); a1 /= np.linalg.norm(a1); a2 = np.cross(n, a1)
            q = np.stack([(X - m) @ a1, (X - m) @ a2], 1); lo = q.min(0) - 3; gs = 0.5
            occ = np.zeros(tuple(np.ceil((q.max(0) + 3 - lo) / gs).astype(int) + 1), np.uint8)
            gi = ((q - lo) / gs).astype(int); occ[gi[:, 0], gi[:, 1]] = 1
            occ = binary_fill_holes(cv2.dilate(occ, np.ones((5, 5), np.uint8)))
            hv = (V - m) @ n; qv = np.stack([(V - m) @ a1, (V - m) @ a2], 1); vi = ((qv - lo) / gs).astype(int)
            inb = (vi >= 0).all(1) & (vi[:, 0] < occ.shape[0]) & (vi[:, 1] < occ.shape[1])
            foot = np.zeros(len(V), bool); foot[inb] = occ[vi[inb, 0], vi[inb, 1]]
            near = foot & (hv > MIN_H) & (hv < prot + 4) & (np.linalg.norm(V - c0, axis=1) < 60)
        else: n = np.array([0, 0, 1.]); prot = float("nan")
        f = np.where(near[Fv].all(1) & (hold_face < 0))[0]
        if len(f):                                              # 가장 큰 덩어리만 (옆 작은 홀드·테이프 조각 빼기)
            sm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(Fv[f]))
            cl, cn, _ = sm.cluster_connected_triangles(); cl = np.asarray(cl); f = f[cl == np.argmax(cn)]
        hi = len(holds); hold_face[f] = hi
        if len(f):
            X = V[np.unique(Fv[f])]; c0 = X.mean(0)
            if len(ring) > 50: prot = float(np.percentile((X - m) @ n, 99.5))
        e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        holds.append(dict(id=PRE[hk] + hid, color=lj[hid]["color"], source=hk, center_cm=np.round(c0, 2).tolist(),
                          bbox_min_cm=np.round(X.min(0), 2).tolist(), bbox_max_cm=np.round(X.max(0), 2).tolist(),
                          width_cm=round(float(np.ptp(X @ e1)), 1), height_cm=round(float(np.ptp(X @ e2)), 1),
                          protrusion_cm=round(prot, 1), wall_normal=np.round(n, 3).tolist(), n_tris=int(len(f))))
order = sorted(range(len(holds)), key=lambda i: (-round(holds[i]["center_cm"][1] / 30), holds[i]["center_cm"][0]))  # 위→아래, 왼→오
remap = {old: new for new, old in enumerate(order)}; holds = [holds[i] for i in order]
for new, h in enumerate(holds): h["num"] = new + 1; h["file"] = f"parts/hold_{new + 1:03d}.ply"
hold_face = np.array([remap[x] if x >= 0 else -1 for x in hold_face])


def save_ply(path, Vx, Fx, Cx):
    used = np.unique(Fx); mp = -np.ones(len(Vx), int); mp[used] = np.arange(len(used))
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vx[used]), o3d.utility.Vector3iVector(mp[Fx]))
    m.vertex_colors = o3d.utility.Vector3dVector(np.clip(Cx[used], 0, 1)); m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(path, m, write_ascii=False)


for i, h in enumerate(holds): save_ply(OUT + h["file"], V, Fv[hold_face == i], Cv)
save_ply(OUT + "parts/wall_video.ply", V, Fv[hold_face < 0], Cv)
wm = o3d.io.read_triangle_mesh(OUT + "parts/wall_video.ply")       # 뷰어용 가벼운 벽 (홀드는 원래 해상도)
if len(wm.triangles) > 700_000: wm = wm.simplify_quadric_decimation(700_000)
wm.compute_vertex_normals(); o3d.io.write_triangle_mesh(OUT + "parts/wall_video_light.ply", wm, write_ascii=False)
save_ply(OUT + "parts/wall_lidar.ply", Lw, Lkeep, Lc)
save_ply(OUT + "wall_cm_full.ply", np.concatenate([V, Lw]), np.concatenate([Fv, Lkeep + len(V)]), np.concatenate([Cv, Lc]))
json.dump(sorted(os.listdir(OUT + "parts")), open(OUT + "parts/index.json", "w"))

# ---- 카메라 (모든 영상 프레임, 벽 cm 기준 x_cam = R X + t)
cams_out = dict(convention="x_cam = R @ X_wall + t (cm). OPENCV params = fx, fy, cx, cy, k1, k2, p1, p2. 이미지 = b_mintorange_1102/" + IMGDIR[len(W):] + "<name>",
                cameras={}, images=[])
for hk, model in CLOUD.items():
    T = TL[hk]; sc = np.cbrt(np.linalg.det(T[:3, :3])); Rot = T[:3, :3] / sc
    Rw = B @ Rot; b = 100 * B @ (T[:3, 3] - o)                  # X_wall = 100 sc Rw X_colmap + b
    for l in open(W + model + "/sparse_txt/cameras.txt"):
        if l.startswith("#"): continue
        t = l.split(); cams_out["cameras"][f"{model}:{t[0]}"] = dict(model=t[1], width=int(t[2]), height=int(t[3]), params=[float(x) for x in t[4:]])
    for name, cid, R, tt, _ in cams_of(model, T):
        R2 = R @ Rw.T; t2 = 100 * sc * tt - R2 @ b
        cams_out["images"].append(dict(name=name, camera=f"{model}:{cid}", R=np.round(R2, 6).tolist(), t_cm=np.round(t2, 3).tolist(),
                                       center_cm=np.round(-R2.T @ t2, 2).tolist()))
json.dump(cams_out, open(OUT + "sim_export/cameras_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(dict(units="cm", frame="x 오른쪽, y 위(중력 반대), z 벽 밖(클라이머 쪽). 원점 y=0 은 바닥", gravity_unit_in_wall_frame=[0, -1, 0], holds=holds),
          open(OUT + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(dict(origin_lidar_m=o.tolist(), axes_rows_lidar=B.tolist(), lidar="Copy of 3.glb", note="X_wall_cm = (X_lidar_m - origin) @ axes.T * 100"),
          open(OUT + "frame.json", "w"), indent=1)


# ---- 투영 확인
def project(cam, R2, t2, X):
    fx, fy, cx, cy, k1, k2, p1, p2 = cam["params"]; Xc = X @ np.array(R2).T + t2; x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x); yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([fx * xd + cx, fy * yd + cy], 1), Xc[:, 2]


Hc = np.array([h["center_cm"] for h in holds]); tiles = []
for want in ["v02_0005", "v03_0020", "v06_0004", "v00_0019"]:
    im_ = [c for c in cams_out["images"] if c["name"].split("/")[-1].startswith(want)]
    if not im_: continue
    c = im_[0]; img = cv2.imread(IMGDIR + c["name"])
    uv, z = project(cams_out["cameras"][c["camera"]], c["R"], np.array(c["t_cm"]), Hc)
    for h, (uu, vv), zz in zip(holds, uv, z):
        if zz > 0 and 0 <= uu < img.shape[1] and 0 <= vv < img.shape[0]:
            cv2.circle(img, (int(uu), int(vv)), 30, (255, 255, 0), 8); cv2.putText(img, h["id"], (int(uu) + 35, int(vv)), 0, 3, (255, 255, 0), 8)
    cv2.putText(img, c["name"], (30, 120), 0, 3, (0, 0, 255), 8)
    tiles.append(cv2.resize(img, (540, int(540 * img.shape[0] / img.shape[1]))))
hh = max(t.shape[0] for t in tiles)
cv2.imwrite(OUT + "sim_export/check_projection.jpg", np.hstack([cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, 0) for t in tiles]))
print("카메라 중심 z 중앙", np.median([c["center_cm"][2] for c in cams_out["images"]]), "cm, y 중앙", np.median([c["center_cm"][1] for c in cams_out["images"]]))
for h in holds: print(h["num"], h["id"], h["color"], "중심", h["center_cm"], "가로", h["width_cm"], "세로", h["height_cm"], "돌출", h["protrusion_cm"], "tris", h["n_tris"])
extra = [dict(id="N-" + nid, color=c, center_cm=np.round(Y.mean(0), 1).tolist(), n_pts=len(Y)) for nid, c, Y in NEW if nid not in used_new]
json.dump(extra, open(W + "candidates_new_all.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("확정 11개에 안 붙은 새 후보", len(extra), "개 →", W + "candidates_new_all.json")
