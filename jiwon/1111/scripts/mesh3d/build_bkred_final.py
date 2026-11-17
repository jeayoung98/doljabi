"""1102 검정·빨강 벽: 문제 기준으로 홀드를 다시 나눠 시뮬용 최종본을 만든다 → out/mesh3d/bkred_1102/final/

입력
- blender/wall_cm_panels_300k.ply           벽 전체 메시 (벽 cm 좌표, 홀드 포함)
- blender/wall_cm_panels_300k_parts/*.ply   예전 자동 분리 조각 (돌출 1.5cm 이상). 벽판 덩어리·잡음이 섞여 있음
- lift_video3/holds_final.json + lift_points.npz   사람이 확정한 문제 홀드 19개 (K=검정, R=빨강), 영상 모델 좌표
- video_to_photo.npz + blender/wall_cm_panels_300k_frame.json   영상 모델 → 사진 모델 → 벽 cm

처리
1) 메시에서 떠 있는 작은 조각(면 500개 미만) 삭제
2) target: 확정 홀드 점(씨앗)을 메시 표면에 붙게 조금 옮긴 뒤, 벽면에서 본 씨앗 윤곽(넓혀서 구멍 채움) 안이면서
   주변 벽면(바깥 3~12cm 고리 평면)보다 MIN_H 넘게 나온 면 = 그 홀드
3) notTarget: 예전 조각 중 target 에 안 들어간 면 → 이어진 덩어리마다
   - 70cm 넘는 덩어리(벽판이 통째로 잡힌 것)는 벽 색과 다른 면만 다시 덩어리로
   - 면 150개 이상, 크기 4~70cm, 주변 벽면보다 1.5cm 이상 나온 것만 홀드. 나머지는 벽으로
4) 나머지 = 벽. 벽에 남은 작은 조각도 삭제
"""
import json, os, colorsys, numpy as np, trimesh, open3d as o3d, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import binary_fill_holes

W = "out/mesh3d/bkred_1102/"; OUT = os.environ.get("BKRED_OUT", W + "final/")
MIN_H, MIN_JUNK, BIG_CM, MAX_EDGE = 0.8, 500, 70, 5.0
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bkred_problems import load_defs, problem_objects, SEED_PROBLEM
PLIST = problem_objects(load_defs(os.environ.get("BKRED_OUTL", W + "outlines_1102-01.json")))   # 3D 문제 편집에서 만든 문제까지
PROBLEMS = {P["problem_id"]: P for P in PLIST}
os.makedirs(OUT + "parts", exist_ok=True); os.makedirs(OUT + "sim_export", exist_ok=True)
for f in os.listdir(OUT + "parts"): os.remove(OUT + "parts/" + f)

# ---- 1) 메시 + 떠 있는 조각 삭제
M = trimesh.load(W + "blender/wall_cm_panels_300k.ply", process=False)
V = np.asarray(M.vertices); Fa = np.asarray(M.faces); Cv = np.asarray(M.visual.vertex_colors[:, :3]) / 255.0
lab = trimesh.graph.connected_component_labels(M.face_adjacency, node_count=len(Fa)); cnt = np.bincount(lab)
keep = cnt[lab] >= MIN_JUNK; print("떠 있는 조각", int((cnt < MIN_JUNK).sum()), "개, 면", int((~keep).sum()), "삭제")
F = Fa[keep]; fc = V[F].mean(1); kfc = cKDTree(fc)
fedge = np.linalg.norm(V[F][:, [1, 2, 0]] - V[F], axis=2).max(1)
okf = fedge <= MAX_EDGE                                 # 빈 곳 메우며 생긴 큰 삼각형(가짜 면)은 홀드에 안 넣고 벽으로
Ms = trimesh.Trimesh(V, F, process=False); Ps = trimesh.sample.sample_surface(Ms, 1_500_000, seed=0)[0]; kPs = cKDTree(Ps)

# 예전 자동 조각 번호 (면 중심으로 대응)
old = json.load(open(W + "sim_export/holds_wall_cm.json", encoding="utf-8"))["holds"]
part = np.full(len(F), -1)
for i, h in enumerate(old):
    pm = trimesh.load(W + h["file"], process=False); d, j = kfc.query(pm.triangles_center); part[j[d < 1e-3]] = i
print("예전 조각 면", int((part >= 0).sum()))


def ring_plane(Xh, rin=3, rout=12):                     # 홀드 바깥 고리의 벽 표면 점으로 평면
    c = Xh.mean(0); r = np.linalg.norm(Xh - c, axis=1).max() + rout
    R_ = Ps[kPs.query_ball_point(c, r)]
    if len(R_) == 0: return None
    dh = cKDTree(Xh).query(R_)[0]; R_ = R_[(dh > rin) & (dh < rout)]
    if len(R_) < 50: return None
    m = R_.mean(0); n = np.linalg.svd(R_ - m)[2][2]; n = n if n[2] > 0 else -n
    return m, n


def hsv(rgb): return np.array([colorsys.rgb_to_hsv(*c) for c in rgb])


def color_name(rgb):
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    if v < 0.22: return "black"
    if s < 0.18: return "white" if v > 0.75 else "gray"
    h *= 360
    for lo, hi, nm in [(0, 15, "red"), (15, 40, "orange"), (40, 70, "yellow"), (70, 170, "green"), (170, 200, "mint"),
                       (200, 255, "blue"), (255, 290, "purple"), (290, 340, "pink"), (340, 361, "red")]:
        if lo <= h < hi: return nm


# ---- 2) target: 확정 홀드 19개
D = np.load(W + "video_to_photo.npz"); s, Rv, tv = float(D["s"]), D["R"], D["t"]
fr = json.load(open(W + "blender/wall_cm_panels_300k_frame.json", encoding="utf-8"))
Rf = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
def to_cm(X): return (np.asarray(X) - fr["plane_point_world"]) @ Rf.T * fr["cm_per_unit"] - fr["origin_offset_cm"]
L = np.load(W + "lift_video3/lift_points.npz"); final = json.load(open(W + "lift_video3/holds_final.json", encoding="utf-8"))
role = np.full(len(F), -1); holds = []
for h in final:
    X = to_cm(L["P"][L["idx_" + h["id"]]] @ (s * Rv).T + tv)
    for _ in range(3):                                  # 씨앗을 메시 표면 쪽으로 (정합 오차 2cm 안팎 보정)
        d, j = kPs.query(X); ok = d < 5
        if ok.sum() > 20: X = X + np.median(Ps[j[ok]] - X[ok], 0)
    rp = ring_plane(X)
    if rp is None: print("!!", h["id"], "고리 평면 실패"); continue
    m, n = rp; a1 = np.cross([0, 1, 0], n); a1 /= np.linalg.norm(a1); a2 = np.cross(n, a1)
    q = np.stack([(X - m) @ a1, (X - m) @ a2], 1); lo = q.min(0) - 3; gs = 0.5
    occ = np.zeros(tuple(np.ceil((q.max(0) + 3 - lo) / gs).astype(int) + 1), np.uint8)
    gi = ((q - lo) / gs).astype(int); occ[gi[:, 0], gi[:, 1]] = 1
    occ = binary_fill_holes(cv2.dilate(occ, np.ones((5, 5), np.uint8)))
    prot0 = np.percentile((X - m) @ n, 98)
    hv = (fc - m) @ n; qv = np.stack([(fc - m) @ a1, (fc - m) @ a2], 1); vi = ((qv - lo) / gs).astype(int)
    inb = (vi >= 0).all(1) & (vi[:, 0] < occ.shape[0]) & (vi[:, 1] < occ.shape[1])
    foot = np.zeros(len(F), bool); foot[inb] = occ[vi[inb, 0], vi[inb, 1]]
    sel = np.where(foot & okf & (hv > MIN_H) & (hv < prot0 + 5) & (role < 0) & (np.linalg.norm(fc - X.mean(0), axis=1) < 80))[0]
    if len(sel):                                        # 이어진 덩어리 중 큰 것들만 (가장 큰 것의 20% 이상)
        sm = trimesh.Trimesh(V, F[sel], process=False)
        cl = trimesh.graph.connected_component_labels(sm.face_adjacency, node_count=len(sel)); cn = np.bincount(cl)
        sel = sel[cn[cl] >= max(30, 0.2 * cn.max())]
    role[sel] = len(holds)
    holds.append(dict(source_id=h["id"], role="target", problem_ids=[SEED_PROBLEM[h["color"]]], color=h["color"],
                      is_volume=bool(h.get("volume", False)), _n=n, _m=m))
    print(h["id"], h["color"], "면", len(sel))

# ---- 2b) target 넓히기: 씨앗이 홀드 일부에만 있으면 절반만 잡힌다 → 같은 색으로 이어진 면(벽면보다 나온 것)까지
adj = Ms.face_adjacency; fcol = Cv[F].mean(1); A_, B_ = adj[:, 0], adj[:, 1]
for ti, h in enumerate(holds):
    cur = role == ti
    if not cur.any(): continue
    m, n = h["_m"], h["_n"]; ref = np.median(fcol[cur], 0); c0 = fc[cur].mean(0); n0 = int(cur.sum())
    ok = okf & (np.linalg.norm(fcol - ref, axis=1) < 0.15) & ((fc - m) @ n > MIN_H) & (role < 0) & (np.linalg.norm(fc - c0, axis=1) < 60)
    for _ in range(150):
        nb = np.zeros(len(F), bool); nb[B_[cur[A_] & ok[B_] & ~cur[B_]]] = True; nb[A_[cur[B_] & ok[A_] & ~cur[A_]]] = True
        if not nb.any(): break
        cur |= nb
    role[cur & (role < 0)] = ti
    if cur.sum() > n0 * 1.05: print("  넓힘", h["source_id"], n0, "→", int(cur.sum()))

# ---- 2c) 사람이 그린 아웃라인 (outline_tool.html → outlines_1102-01.json). 있으면 그 다각형 안은 그려진 대로
#      hold 다각형: 안에서 벽면보다 MIN_H 넘게 나온 면 전부 = 그 홀드 하나 (문제 홀드면 기존 면을 버리고 교체)
#      wall 다각형: 안의 면은 홀드에서 빼고 벽으로
from matplotlib.path import Path as MPath
OUTL = os.environ.get("BKRED_OUTL", W + "outlines_1102-01.json"); forced_wall = np.zeros(len(F), bool)
if os.path.exists(OUTL):
    src2i = {h["source_id"]: i for i, h in enumerate(holds)}; npoly = 0
    pgs = json.load(open(OUTL, encoding="utf-8"))["polygons"]
    # 같은 홀드 이름(source_id)이 붙은 외곽선이 여럿이면(도구에서 다시 그리다 이름이 따라붙은 경우) 원래 그 홀드 자리에 가장 가까운 것만 이름을 가짐
    from collections import defaultdict
    bysrc = defaultdict(list)
    for gi_, pg in enumerate(pgs):
        if pg["kind"] == "hold" and pg.get("source_id") in src2i: bysrc[pg["source_id"]].append(gi_)
    for sid, gl in bysrc.items():
        if len(gl) < 2: continue
        ti = src2i[sid]; c0 = fc[role == ti][:, :2].mean(0) if (role == ti).any() else None
        def score(gi_):
            q = np.concatenate([np.array(pp) for pp in (pgs[gi_].get("parts") or [pgs[gi_]["points_cm"]])])
            return np.linalg.norm(q.mean(0) - c0) + 0.5 * np.ptp(q, 0).max() if c0 is not None else np.ptp(q, 0).max()
        best = min(gl, key=score)
        for gi_ in gl:
            if gi_ != best: pgs[gi_] = {**pgs[gi_], "source_id": None}; print("  이름 겹침", sid, "→ 외곽선", gi_, "는 다른 홀드로")
    for pg in sorted(pgs, key=lambda g: g["kind"] != "wall"):     # 벽으로 먼저, 홀드 외곽선 나중 (그린 순서와 상관없이 홀드가 남게)
        inside = np.zeros(len(F), bool); npoly += 1                # parts: 여러 조각 (합친 홀드). 예전 형식 points_cm 도 읽음
        for pp in (pg.get("parts") or [pg["points_cm"]]): inside |= MPath(np.array(pp)).contains_points(fc[:, :2])
        if pg["kind"] == "wall": role[inside] = -1; forced_wall |= inside; continue
        X = V[np.unique(F[inside])]; rp = ring_plane(X, 2, 10)
        if rp is None: print("!! 아웃라인 고리 평면 실패", pg.get("source_id")); continue
        m, n = rp; sel = inside & okf & ((fc - m) @ n > MIN_H)
        parts = [np.round(np.array(pp), 2).tolist() for pp in (pg.get("parts") or [pg["points_cm"]])]
        if pg.get("source_id") in src2i:
            ti = src2i[pg["source_id"]]; role[role == ti] = -1; role[sel] = ti
            holds[ti].update(_m=m, _n=n, _locked=True, _outline=parts, hold_type=pg.get("hold_type") or holds[ti].get("hold_type"))
            if "problem_ids" in pg: holds[ti]["problem_ids"] = list(pg["problem_ids"])      # 도구에서 직접 정한 문제 소속이 우선
            print("  아웃라인", pg["source_id"], "면", int(sel.sum()))
        else:
            role[sel] = len(holds)
            holds.append(dict(source_id=None, role="notTarget", problem_ids=list(pg.get("problem_ids") or []), color=color_name(np.median(fcol[sel], 0)),
                              is_volume=bool(np.ptp(X[:, :2], 0).max() > 40), _n=n, _m=m, _locked=True, _outline=parts, hold_type=pg.get("hold_type")))
    print("아웃라인 다각형", npoly, "개 반영")

# ---- 3) notTarget: 예전 조각 면 + 벽 색과 다른 면 → 이어진 덩어리. 70cm 넘는 덩어리는 색으로 다시 나눔
wall_rgb = np.median(fcol[part < 0], 0); wh = colorsys.rgb_to_hsv(*wall_rgb); print("벽 색", np.round(wall_rgb, 2))
fh = hsv(fcol); colorful = (fh[:, 1] > 0.25) | (fh[:, 2] < 0.22) | (np.abs(fh[:, 2] - wh[2]) > 0.3)
giant = np.array([np.ptp(np.array([h["bbox_min_cm"], h["bbox_max_cm"]])[:, :2], 0).max() > BIG_CM for h in old] + [False])
part_ok = (part >= 0) & ~giant[part]                    # 벽판이 통째로 잡힌 예전 조각은 빼고, 그 안에선 색 다른 면만
rest = np.where((part_ok | colorful) & okf & ~forced_wall & (role < 0))[0]
KCRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def comps(fs):
    if len(fs) == 0: return []
    sm_ = trimesh.Trimesh(V, F[fs], process=False)
    c_ = trimesh.graph.connected_component_labels(sm_.face_adjacency, node_count=len(fs))
    return [fs[c_ == q] for q in range(c_.max() + 1)]


def split(fs, depth=0):                                 # 70cm 넘는 덩어리 = 여러 홀드가 붙은 것 → 색 k-means 로 나눠 다시 (최대 3번)
    if len(fs) < 150: return []
    if np.ptp(V[np.unique(F[fs])][:, :2], 0).max() <= BIG_CM or depth >= 3: return [fs]
    _, km, _ = cv2.kmeans(fcol[fs].astype(np.float32), 4, None, KCRIT, 3, cv2.KMEANS_PP_CENTERS)
    out_ = []
    for j in range(4):
        for c in comps(fs[km.ravel() == j]): out_ += split(c, depth + 1)
    return out_


cands = []
for c in comps(rest): cands += split(c)
nt = 0
for fs in cands:
    X = V[np.unique(F[fs])]; ext = np.ptp(X[:, :2], 0).max()
    if len(fs) < 150 or ext < 4 or ext > BIG_CM: continue
    rp = ring_plane(X)
    if rp is None: continue
    m, n = rp; prot = np.percentile((X - m) @ n, 98)
    if prot < 1.5: continue
    role[fs] = len(holds); nt += 1
    holds.append(dict(source_id=None, role="notTarget", problem_ids=[], color=color_name(np.median(Cv[F[fs]].mean(1), 0)),
                      is_volume=bool(ext > 40), _n=n, _m=m))
print("notTarget 홀드", nt, "개 (후보 덩어리", len(cands), ")")

# ---- 3b) 붙어 있고 색이 비슷한 조각 합치기 (큰 홀드가 음영 때문에 여러 조각으로 나뉜 것)
#      notTarget 끼리: 색 차 < 0.12. target 에 붙는 notTarget: 색 차 < 0.18. target 끼리는 합치지 않음. 합친 크기 70cm 이하만
par = list(range(len(holds)))
def find(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
ra, rb = role[A_], role[B_]; e = (ra >= 0) & (rb >= 0) & (ra != rb)
pairs = np.unique(np.sort(np.stack([ra[e], rb[e]], 1), 1), axis=0)
mcol = {i: np.median(fcol[role == i], 0) for i in range(len(holds))}
nm = 0
for i, j in sorted(pairs.tolist(), key=lambda p: np.linalg.norm(mcol[p[0]] - mcol[p[1]])):
    ri, rj = find(i), find(j)
    if ri == rj: continue
    ti, tj = holds[ri]["role"] == "target", holds[rj]["role"] == "target"
    if ti and tj: continue
    if holds[ri].get("_locked") or holds[rj].get("_locked"): continue   # 사람이 그린 홀드는 그대로
    d = np.linalg.norm(mcol[ri] - mcol[rj])
    if d > (0.18 if (ti or tj) else 0.12): continue
    X = V[np.unique(F[(role == ri) | (role == rj)])]
    if np.ptp(X[:, :2], 0).max() > (150 if (ti or tj) else BIG_CM): continue   # 문제 홀드는 큰 것(R4 약 1m)도 있음
    keep_, drop_ = (ri, rj) if (ti or not tj) and (ti or (role == ri).sum() >= (role == rj).sum()) else (rj, ri)
    role[role == drop_] = keep_; par[drop_] = keep_; mcol[keep_] = np.median(fcol[role == keep_], 0); nm += 1
print("붙은 조각 합침", nm, "번")

# ---- 4) 벽 = 나머지
# (홀드 사이에 남은 작은 벽 조각은 지우면 벽에 구멍이 나므로 그대로 벽으로 둔다. 떠 있는 잡음은 1)에서 이미 삭제)

# ---- 번호 (위→아래, 왼→오), 통계, 저장
for i, h in enumerate(holds):
    X = V[np.unique(F[role == i])]; h["_X"] = X
order = sorted([i for i in range(len(holds)) if len(holds[i]["_X"])], key=lambda i: (-round(holds[i]["_X"].mean(0)[1] / 30), holds[i]["_X"].mean(0)[0]))
lab_new = np.full(len(F), -1); lab_new[role == -2] = -2; out = []


def save_ply(path, faces):
    used = np.unique(F[faces]); mp = -np.ones(len(V), int); mp[used] = np.arange(len(used))
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V[used]), o3d.utility.Vector3iVector(mp[F[faces]]))
    m.vertex_colors = o3d.utility.Vector3dVector(np.clip(Cv[used], 0, 1)); m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(path, m, write_ascii=False)


for k, i in enumerate(order, 1):
    h = holds[i]; X = h["_X"]; n, m = h["_n"], h["_m"]; fs = np.where(role == i)[0]; lab_new[fs] = k
    e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    hid = f"H{k:03d}"; save_ply(OUT + f"parts/{hid}.ply", fs)
    out.append(dict(hold_id=hid, problem_ids=h["problem_ids"], source_id=h["source_id"], color=h["color"],
                    is_volume=h["is_volume"], file=f"parts/{hid}.ply", center_cm=np.round(X.mean(0), 2).tolist(),
                    bbox_min_cm=np.round(X.min(0), 2).tolist(), bbox_max_cm=np.round(X.max(0), 2).tolist(),
                    width_cm=round(float(np.ptp(X @ e1)), 1), height_cm=round(float(np.ptp(X @ e2)), 1),
                    protrusion_cm=round(float(np.percentile((X - m) @ n, 99.5)), 1), wall_normal=np.round(n, 3).tolist(),
                    n_tris=int(len(fs)), hold_type=h.get("hold_type"), wall_point_cm=np.round(m, 2).tolist(),
                    outline_cm=h.get("_outline")))                   # outline_cm: 사람이 그린 외곽선 (있으면 고해상도도 이걸로 자름)
if os.path.exists(OUTL):                                # 아웃라인 도구의 유형(점 → 그 자리에서 맨 앞에 보이는 홀드)
    for t in json.load(open(OUTL, encoding="utf-8")).get("types", []):
        near = np.where((np.linalg.norm(fc[:, :2] - np.array(t["pt_cm"]), axis=1) < 1.5) & (lab_new > 0))[0]
        if len(near): out[lab_new[near[np.argmax(fc[near, 2])]] - 1]["hold_type"] = t["hold_type"]
    for t in json.load(open(OUTL, encoding="utf-8")).get("problems", []):        # 도구에서 정한 문제 소속 (점 → 홀드)
        near = np.where((np.linalg.norm(fc[:, :2] - np.array(t["pt_cm"]), axis=1) < 1.5) & (lab_new > 0))[0]
        if len(near): out[lab_new[near[np.argmax(fc[near, 2])]] - 1]["problem_ids"] = list(t["problem_ids"])
save_ply(OUT + "parts/wall.ply", np.where(lab_new == -1)[0])
save_ply(OUT + "wall_cm_full.ply", np.where(lab_new != -2)[0])
np.save(OUT + "face_hold_label.npy", np.maximum(lab_new[lab_new != -2], 0).astype(np.int16))   # wall_cm_full.ply 면 순서: 0=벽, k=H{k:03d}

for h in out: h["problem_ids"] = [p for p in h["problem_ids"] if p in PROBLEMS]     # 지운 문제는 뺌
for P in PROBLEMS.values(): P["target_hold_ids"] = [h["hold_id"] for h in out if P["problem_id"] in h["problem_ids"]]
grav = [-0.069, -0.982, 0.178]                       # 바닥 매트 면에서 구한 값. 다시 만든 뒤에는 set_floor_bkred.py 를 돌려 floor_plane 까지 넣는다
wall = dict(wall_id="1102-01", gym="1102암장", name="검정·빨강 홀드 벽", units="cm",
            frame="x 벽 정면에서 본 오른쪽, y 주 벽판을 따라 위(중력 아님), z 벽 밖(클라이머 쪽). 원점 x·y 벽 가운데, z=0 주 벽판",
            gravity_unit_in_wall_frame=grav, floor_y_cm=None, mesh_full="wall_cm_full.ply", mesh_wall="parts/wall.ply",
            face_hold_label="face_hold_label.npy", n_holds=len(out), problem_ids=[P["problem_id"] for P in PROBLEMS.values()])
json.dump(dict(wall=wall, holds=out), open(OUT + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(dict(problems=list(PROBLEMS.values())), open(OUT + "sim_export/problems.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.makedirs(OUT + "sim_export/problems", exist_ok=True)
for P in PROBLEMS.values():                             # 문제 하나 = 파일 하나. 벽의 모든 홀드에 이 문제 기준 role
    tg = set(P["target_hold_ids"])
    json.dump(dict(problem=P, wall=wall, holds=[dict(hold_id=h["hold_id"], role="target" if h["hold_id"] in tg else "notTarget",
                                                     **{k: v for k, v in h.items() if k != "hold_id"}) for h in out]),
              open(OUT + f"sim_export/problems/{P['problem_id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(P["problem_id"], P["name"], "target", len(tg), "/ notTarget", len(out) - len(tg))
cj = json.load(open(W + "sim_export/cameras_wall_cm.json", encoding="utf-8")); cam = dict(cj["camera"])   # 02.b 와 같은 카메라 형식으로
cam["params"] = [cam["params"][k] for k in ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"]]
json.dump(dict(units="cm", convention="x_cam = R @ X_wall + t_cm (cm). 카메라 축 x 오른쪽, y 아래, z 앞(OpenCV). OPENCV params = fx, fy, cx, cy, k1, k2, p1, p2",
               image_root="bkred_1102/", cameras={"photo": cam},
               images=[dict(name=i["image"], camera="photo", R=i["R_cam_from_wall"], t_cm=i["t_cm"], center_cm=i["center_cm"]) for i in cj["images"]]),
          open(OUT + "sim_export/cameras_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(fr, open(OUT + "frame.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("홀드", len(out))
for h in out:
    if h["problem_ids"]: print(h["hold_id"], h["problem_ids"][0], h["source_id"], h["color"], "가로", h["width_cm"], "세로", h["height_cm"], "돌출", h["protrusion_cm"], "면", h["n_tris"])
