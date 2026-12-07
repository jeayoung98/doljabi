"""build_bkred_final.py 결과(final/)의 홀드를 원본 점구름으로 다시 만들어 최대한 자세하게, 벽은 줄여서 가볍게.

- 홀드: 지금 홀드 면 근처(NEAR cm)의 원본 점(merged_photo_video.ply, 점 간격 약 0.3cm) → 0.2cm 격자 → 법선(가까운 카메라 쪽)
        → Poisson → 실제 점에서 TRIM cm 넘게 떨어진 면 삭제 → 면마다 가장 가까운 기존 면의 홀드 번호를 받음
        (번호·문제 구분은 그대로). 고해상도가 기존보다 너무 작게 나오면 기존 면을 그대로 씀
- 벽: 홀드를 뺀 벽 면을 WALL_TRIS 개로 줄임
- wall_cm_full.ply, face_hold_label.npy, parts/, holds_wall_cm.json, problems/*.json 을 새로 씀
사용: python refine_holds_hires.py   (build_bkred_final.py 다음에 실행)
"""
import json, os, numpy as np, trimesh, open3d as o3d
from scipy.spatial import cKDTree

B = "out/mesh3d/bkred_1102/"; D = os.environ.get("BKRED_OUT", B + "final/")
VOX, NRAD, DEPTH, TRIM, NEAR, WALL_TRIS = 0.2, 0.8, 12, 0.6, 4.0, 80000   # 기존 메시가 원본 점에서 1~2cm 떠 있는 곳이 있어 NEAR 넉넉히

fr = json.load(open(D + "frame.json", encoding="utf-8")); R = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
pc = o3d.io.read_point_cloud(B + "merged_photo_video.ply")
P = (np.asarray(pc.points) - fr["plane_point_world"]) @ R.T * fr["cm_per_unit"] - fr["origin_offset_cm"]; Cp = np.asarray(pc.colors)
M = trimesh.load(D + "wall_cm_full.ply", process=False); lab = np.load(D + "face_hold_label.npy")
V, F = np.asarray(M.vertices), np.asarray(M.faces); Cv = np.asarray(M.visual.vertex_colors[:, :3]) / 255.0
assert len(lab) == len(F)
hf = lab > 0

# ---- 1) 홀드 근처 원본 점
S, fi = trimesh.sample.sample_surface(trimesh.Trimesh(V, F[hf], process=False), 2_000_000, seed=0)
d = cKDTree(S).query(P, distance_upper_bound=NEAR)[0]; sel = np.isfinite(d)
q = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[sel])); q.colors = o3d.utility.Vector3dVector(Cp[sel])
q = q.voxel_down_sample(VOX); q.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=NRAD, max_nn=30))
cams = np.array([c["center_cm"] for c in json.load(open(D + "sim_export/cameras_wall_cm.json", encoding="utf-8"))["images"]])
Q, N = np.asarray(q.points), np.asarray(q.normals)
cc = cams[cKDTree(cams).query(Q)[1]]; N[((cc - Q) * N).sum(1) < 0] *= -1; q.normals = o3d.utility.Vector3dVector(N)
print("홀드 근처 점", int(sel.sum()), "→ 격자", len(Q), flush=True)

# ---- 2) Poisson + 지어낸 면 삭제
hm, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(q, depth=DEPTH)
kQ = cKDTree(Q); hm.remove_vertices_by_mask(kQ.query(np.asarray(hm.vertices))[0] > TRIM); hm.remove_unreferenced_vertices()
Vh, Fh = np.asarray(hm.vertices), np.asarray(hm.triangles); Ch = np.asarray(q.colors)[kQ.query(Vh)[1]]
print("고해상도 면", len(Fh), flush=True)

# ---- 3) 고해상도 면 → 기존 면의 홀드 번호 (벽 근처로 나간 면은 버림)
Sa, fa = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), 4_000_000, seed=1)
dd, jj = cKDTree(Sa).query(Vh[Fh].mean(1)); labh = np.where(dd < 3.0, lab[fa[jj]], 0)   # 가장 가까운 기존 면이 벽이면 벽
holds_J = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8"))
# 사람이 외곽선을 그린 홀드: 고해상도 면을 그 외곽선대로 자름 (기존 저해상도 면 경계를 따르면 울퉁불퉁해짐)
from matplotlib.path import Path as MPath
fch = Vh[Fh].mean(1); nout = 0
for h in holds_J["holds"]:
    if not h.get("outline_cm"): continue
    k = int(h["hold_id"][1:]); n = np.array(h["wall_normal"]); m = np.array(h["wall_point_cm"]); nout += 1
    allp = np.concatenate([np.array(pp) for pp in h["outline_cm"]]); lo, hi = allp.min(0) - 1, allp.max(0) + 1
    cand = np.where((fch[:, 0] >= lo[0]) & (fch[:, 0] <= hi[0]) & (fch[:, 1] >= lo[1]) & (fch[:, 1] <= hi[1]))[0]
    ins = np.zeros(len(Fh), bool)
    for pp in h["outline_cm"]: ins[cand] |= MPath(np.array(pp)).contains_points(fch[cand, :2])
    labh[(labh == k) & ~ins] = 0                                       # 외곽선 밖은 이 홀드 아님
    labh[ins & ((fch - m) @ n > 0.8)] = k                              # 외곽선 안 + 벽면보다 나온 면 = 이 홀드
print("그린 외곽선대로 자른 홀드", nout)
out_faces = {}                                          # 홀드 번호 → ('hi', 면 배열) 또는 ('low', 면 배열)
area_low = trimesh.Trimesh(V, F, process=False).area_faces; area_hi = trimesh.Trimesh(Vh, Fh, process=False).area_faces
nfall = nmix = 0
for h in holds_J["holds"]:
    k = int(h["hold_id"][1:]); fs = np.where(labh == k)[0]
    if len(fs):
        sm = trimesh.Trimesh(Vh, Fh[fs], process=False)
        cl = trimesh.graph.connected_component_labels(sm.face_adjacency, node_count=len(fs)); cn = np.bincount(cl)
        fs = fs[cn[cl] >= max(100, 0.1 * cn.max())]
    lowf = np.where(lab == k)[0]
    if area_hi[fs].sum() < 0.3 * area_low[lowf].sum(): out_faces[k] = ("low", lowf, None); nfall += 1; continue
    # 고해상도 면이 없는 빈 곳(원본 점이 부족한 곳)은 기존 면으로 채움
    gap = cKDTree(Vh[np.unique(Fh[fs])]).query(V[F[lowf]].mean(1))[0] > 1.0
    out_faces[k] = ("hi" if not gap.any() else "mix", fs, lowf[gap]); nmix += int(gap.any())
print("기존 면 그대로", nfall, "/ 고해상도+빈 곳 기존 면", nmix, "/ 전체", len(out_faces))

# ---- 4) 벽 줄이기
wm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F[lab == 0]))
wm.vertex_colors = o3d.utility.Vector3dVector(Cv); wm.remove_unreferenced_vertices()
n0 = len(wm.triangles); wm = wm.simplify_quadric_decimation(WALL_TRIS); wm.remove_unreferenced_vertices(); wm.compute_vertex_normals()
print("벽 면", n0, "→", len(wm.triangles))

# ---- 5) 저장 (parts, 전체, 라벨, JSON)
def mk(Vx, Fx, Cx):
    used = np.unique(Fx); mp = -np.ones(len(Vx), int); mp[used] = np.arange(len(used))
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vx[used]), o3d.utility.Vector3iVector(mp[Fx]))
    m.vertex_colors = o3d.utility.Vector3dVector(np.clip(Cx[used], 0, 1)); m.compute_vertex_normals(); return m


for f in os.listdir(D + "parts"): os.remove(D + "parts/" + f)
o3d.io.write_triangle_mesh(D + "parts/wall.ply", wm, write_ascii=False)
allV, allF, allC, allL = [np.asarray(wm.vertices)], [np.asarray(wm.triangles)], [np.asarray(wm.vertex_colors)], [np.zeros(len(wm.triangles), np.int16)]
off = len(allV[0])
for h in holds_J["holds"]:
    k = int(h["hold_id"][1:]); kind, fs, gapf = out_faces[k]
    if kind == "low": m = mk(V, F[fs], Cv)
    else:
        m = mk(Vh, Fh[fs], Ch)
        if kind == "mix": m += mk(V, F[gapf], Cv)
    o3d.io.write_triangle_mesh(D + h["file"], m, write_ascii=False)
    X = np.asarray(m.vertices); n = np.array(h["wall_normal"]); e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    h.update(center_cm=np.round(X.mean(0), 2).tolist(), bbox_min_cm=np.round(X.min(0), 2).tolist(), bbox_max_cm=np.round(X.max(0), 2).tolist(),
             width_cm=round(float(np.ptp(X @ e1)), 1), height_cm=round(float(np.ptp(X @ e2)), 1), n_tris=int(len(m.triangles)),
             mesh_detail={"hi": "hires", "mix": "hires+lowres_fill", "low": "lowres"}[kind])
    allV.append(X); allF.append(np.asarray(m.triangles) + off); allC.append(np.asarray(m.vertex_colors)); allL.append(np.full(len(m.triangles), k, np.int16))
    off += len(X)
full = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.concatenate(allV)), o3d.utility.Vector3iVector(np.concatenate(allF)))
full.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(allC)); full.compute_vertex_normals()
o3d.io.write_triangle_mesh(D + "wall_cm_full.ply", full, write_ascii=False); np.save(D + "face_hold_label.npy", np.concatenate(allL))
W = holds_J["wall"]; W["mesh_note"] = (f"벽은 약 {len(wm.triangles) // 1000}k 삼각형으로 줄임. 홀드는 원본 점구름(점 간격 약 0.3cm)으로 다시 만든 고해상도 "
                                       f"(Poisson, 0.2cm 격자). 홀드와 벽은 서로 붙어 있지 않은 별도 메시")
W["n_tris_wall"] = int(len(wm.triangles)); W["n_tris_holds"] = int(sum(h["n_tris"] for h in holds_J["holds"]))
json.dump(holds_J, open(D + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for P_ in json.load(open(D + "sim_export/problems.json", encoding="utf-8"))["problems"]:
    tg = set(P_["target_hold_ids"])
    json.dump(dict(problem=P_, wall=W, holds=[dict(hold_id=h["hold_id"], role="target" if h["hold_id"] in tg else "notTarget",
                                                   **{k: v for k, v in h.items() if k != "hold_id"}) for h in holds_J["holds"]]),
              open(D + f"sim_export/problems/{P_['problem_id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장: 벽", W["n_tris_wall"], "삼각형, 홀드", W["n_tris_holds"], "삼각형")
for h in holds_J["holds"]:
    if h["problem_ids"]: print(h["hold_id"], h["source_id"], h["mesh_detail"], "면", h["n_tris"], "가로", h["width_cm"], "세로", h["height_cm"])
