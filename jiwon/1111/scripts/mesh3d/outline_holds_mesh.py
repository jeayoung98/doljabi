"""build_bkred_final.py 결과(final/)를 '사람이 그린 정면 외곽선' 모양 그대로 깨끗하게 다시 만든다.
(refine_holds_hires.py 대신 씀 — Poisson 고해상도는 홀드 가장자리가 계단처럼 찢어지고 벽에 긴 삼각형이 튀어나와 지저분했음)

정면(벽 좌표 z 방향) 높이면으로 만든다:
- 벽: 원본 점구름(merged_photo_video.ply)을 WG cm 격자에 모아 앞쪽 표면 평균. 홀드 자리(외곽선 + BAND cm)는 점을 빼고 주변 벽으로 메움
      → 중앙값 + 가우시안으로 매끈하게 → WALL_TRIS 개로 줄임. 즉 홀드를 떼어 낸 벽면.
- 홀드: 외곽선 안을 GS cm 격자로 채운 높이면 + 바닥면(= 그 자리 벽면) → 닫힌 입체.
      높이 = 원본 점(앞쪽 표면) − 벽면. 외곽선 위 점은 벽면 높이로 → 가장자리가 그린 선과 정확히 일치하고 벽에 딱 붙음.
- 외곽선을 안 그린 홀드: 지금 홀드 면의 정면 윤곽을 매끈하게 따서 같은 방법으로.
- wall_cm_full.ply, face_hold_label.npy, parts/, holds_wall_cm.json, problems/*.json 을 새로 씀
사용: python outline_holds_mesh.py   (build_bkred_final.py 다음에 실행)
"""
import json, os, numpy as np, trimesh, open3d as o3d, cv2
from scipy.ndimage import median_filter, gaussian_filter, binary_dilation, binary_fill_holes
from scipy.interpolate import RegularGridInterpolator
from matplotlib.path import Path as MPath

B = "out/mesh3d/bkred_1102/"; D = os.environ.get("BKRED_OUT", B + "final/")
GS, MED, SIG = 0.3, 5, 2.0            # 홀드 격자 cm / 중앙값 칸 / 가우시안 칸
WG, WSIG, BAND, WALL_TRIS = 0.5, 2.0, 1.0, 80000   # 벽 격자 cm / 벽 가우시안 칸 / 홀드 바깥으로 벽 점 뺄 폭 cm / 벽 삼각형

fr = json.load(open(D + "frame.json", encoding="utf-8")); R = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
pc = o3d.io.read_point_cloud(B + "merged_photo_video.ply")
P = (np.asarray(pc.points) - fr["plane_point_world"]) @ R.T * fr["cm_per_unit"] - fr["origin_offset_cm"]; Cp = np.asarray(pc.colors)
M = trimesh.load(D + "wall_cm_full.ply", process=False); lab = np.load(D + "face_hold_label.npy")
V, F = np.asarray(M.vertices), np.asarray(M.faces); Cv = np.asarray(M.visual.vertex_colors[:, :3]) / 255.0
assert len(lab) == len(F)
holds_J = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8"))
print("원본 점", len(P), "/ 기존 면", len(F), "/ 홀드", len(holds_J["holds"]), flush=True)


def raster(tris_xy, lo, shape, gs):
    """삼각형(정면 xy)들을 격자에 칠함 → bool[nx, ny]"""
    mk = np.zeros((shape[1], shape[0]), np.uint8)
    if len(tris_xy): cv2.fillPoly(mk, list(np.round((tris_xy - lo) / gs * 16).astype(np.int32)), 1, shift=4)
    return mk.T.astype(bool)


def raster_polys(polys, lo, shape, gs):
    mk = np.zeros((shape[1], shape[0]), np.uint8)
    cv2.fillPoly(mk, [np.round((np.array(pp) - lo) / gs * 16).astype(np.int32) for pp in polys], 1, shift=4)
    return mk.T.astype(bool)


def auto_outline(k):
    """외곽선을 안 그린 홀드: 지금 홀드 면을 정면으로 칠한 윤곽 → 매끈한 다각형 (cm)"""
    T = V[F[lab == k]][:, :, :2]
    if len(T) == 0: return []
    lo = T.reshape(-1, 2).min(0) - 2; sh = np.ceil((T.reshape(-1, 2).max(0) + 2 - lo) / GS).astype(int) + 1
    mk = raster(T, lo, sh, GS).T.astype(np.uint8)
    mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return []
    amax = max(cv2.contourArea(c) for c in cs); out = []
    for c in cs:
        if cv2.contourArea(c) < max(15, 0.1 * amax): continue
        c = cv2.approxPolyDP(c, 0.4 / GS, True)[:, 0].astype(float)
        if len(c) >= 3: out.append((c * GS + lo).tolist())
    return out


def closest_on_polys(X, polys):
    best = np.full(len(X), np.inf); Y = X.copy()
    for pp in polys:
        a = np.array(pp, float); b = np.roll(a, -1, 0); ab = b - a
        t = np.clip(((X[:, None] - a[None]) * ab[None]).sum(2) / ((ab * ab).sum(1)[None] + 1e-12), 0, 1)
        C = a[None] + t[..., None] * ab[None]; d = np.linalg.norm(C - X[:, None], axis=2); j = d.argmin(1); dj = d[np.arange(len(X)), j]
        u = dj < best; best[u] = dj[u]; Y[u] = C[np.arange(len(X)), j][u]
    return Y, best


def fill(val, has):
    """빈 격자를 주변 값으로 (정규화 가우시안, 점점 넓게)"""
    out = np.where(has, val, 0.0); done = has.copy()
    for s in (1.5, 3, 6, 12, 24, 48):
        if done.all(): break
        num = gaussian_filter(np.where(has, val, 0.0), s); den = gaussian_filter(has.astype(float), s)
        new = ~done & (den > 1e-4); out[new] = num[new] / den[new]; done |= new
    return out


def front_mean(cell, hv, nc, C=None):
    """격자칸마다 앞쪽 표면 평균 (1차 평균보다 0.3cm 넘게 뒤에 있는 점은 뺌)"""
    cnt = np.bincount(cell, minlength=nc); m1 = np.bincount(cell, hv, nc) / np.maximum(cnt, 1)
    f = hv >= m1[cell] - 0.3; c2 = np.bincount(cell[f], minlength=nc)
    val = np.bincount(cell[f], hv[f], nc) / np.maximum(c2, 1)
    col = None if C is None else np.stack([np.bincount(cell[f], C[f, i], nc) / np.maximum(c2, 1) for i in range(3)], -1)
    return val, c2 > 0, col


# ---- 1) 홀드 외곽선 (그린 것 / 자동)
OUTL = {}
for h in holds_J["holds"]:
    k = int(h["hold_id"][1:]); polys = h.get("outline_cm") or []; src = "user"
    if not polys: polys = auto_outline(k); src = "auto"
    if polys: OUTL[k] = (polys, src)

# ---- 2) 벽 높이면 (홀드 자리는 주변으로 메움)
lo = V[:, :2].min(0) - 2; hi = V[:, :2].max(0) + 2; sh = np.ceil((hi - lo) / WG).astype(int) + 1; nx, ny = sh
ext = raster(V[F][:, :, :2], lo, sh, WG)
ext = binary_fill_holes(cv2.morphologyEx(ext.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool))
zref = np.zeros(nx * ny); vi = np.clip(np.round((V[:, :2] - lo) / WG).astype(int), 0, sh - 1); vc = vi[:, 0] * ny + vi[:, 1]
cnt = np.bincount(vc, minlength=nx * ny); zref = fill((np.bincount(vc, V[:, 2], nx * ny) / np.maximum(cnt, 1)).reshape(nx, ny), (cnt > 0).reshape(nx, ny))
holdmask = np.zeros((nx, ny), bool)
for k, (polys, _) in OUTL.items(): holdmask |= raster_polys(polys, lo, sh, WG)
for h in holds_J["holds"]:                                                    # 외곽선 없는(기존 면 그대로 쓸) 홀드 자리도
    k = int(h["hold_id"][1:])
    if k not in OUTL: holdmask |= raster(V[F[lab == k]][:, :, :2], lo, sh, WG)
holdmask = binary_dilation(holdmask, iterations=int(round(BAND / WG)))
pi = np.round((P[:, :2] - lo) / WG).astype(int); ok = (pi >= 0).all(1) & (pi[:, 0] < nx) & (pi[:, 1] < ny)
pc_ = np.where(ok, pi[:, 0] * ny + np.clip(pi[:, 1], 0, ny - 1), 0); ok &= ext.ravel()[pc_] & ~holdmask.ravel()[pc_]
ok &= np.abs(P[:, 2] - zref.ravel()[pc_]) < 4                                 # 벽에서 먼 점(바닥·천장·떠다니는 점) 빼기
zw, hw, cw = front_mean(pc_[ok], P[ok, 2], nx * ny, Cp[ok])
zw = fill(zw.reshape(nx, ny), hw.reshape(nx, ny)); cw = np.stack([fill(cw[:, i].reshape(nx, ny), hw.reshape(nx, ny)) for i in range(3)], -1)
zw = gaussian_filter(median_filter(zw, MED), WSIG); cw = gaussian_filter(cw, (1, 1, 0))
print("벽 격자", nx, "x", ny, "/ 벽 범위 칸", int(ext.sum()), "/ 벽 점", int(ok.sum()), flush=True)
gxs, gys = lo[0] + WG * np.arange(nx), lo[1] + WG * np.arange(ny)
ZW = RegularGridInterpolator((gxs, gys), zw, bounds_error=False, fill_value=None)
CW = RegularGridInterpolator((gxs, gys), cw, bounds_error=False, fill_value=None)

idx = -np.ones((nx, ny), int); idx[ext] = np.arange(ext.sum())
a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]; q = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
Fw = np.concatenate([np.stack([a[q], b[q], c[q]], 1), np.stack([a[q], c[q], d[q]], 1)])
GX, GY = np.meshgrid(gxs, gys, indexing="ij")
wm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.column_stack([GX[ext], GY[ext], zw[ext]])), o3d.utility.Vector3iVector(Fw))
wm.vertex_colors = o3d.utility.Vector3dVector(np.clip(cw[ext], 0, 1))
n0 = len(wm.triangles); wm = wm.simplify_quadric_decimation(WALL_TRIS); wm.remove_unreferenced_vertices(); wm.compute_vertex_normals()
print("벽 면", n0, "→", len(wm.triangles), flush=True)

# ---- 3) 홀드: 외곽선 안 높이면 + 바닥(벽면)
from scipy.spatial import cKDTree
kP2 = cKDTree(P[:, :2])


def height_hold(polys, prot):
    allp = np.concatenate([np.array(pp) for pp in polys]); lo_ = allp.min(0) - 3 * GS; hi_ = allp.max(0) + 3 * GS
    mx, my = (np.ceil((hi_ - lo_) / GS).astype(int) + 1)
    gx, gy = np.meshgrid(lo_[0] + GS * np.arange(mx), lo_[1] + GS * np.arange(my), indexing="ij")
    inside = np.zeros(mx * my, bool)
    for pp in polys: inside |= MPath(np.array(pp)).contains_points(np.stack([gx.ravel(), gy.ravel()], 1))
    inside = inside.reshape(mx, my)
    if inside.sum() < 6: return None
    zb = ZW(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(mx, my)
    ids = kP2.query_ball_point((lo_ + hi_) / 2, np.linalg.norm(hi_ - lo_) / 2 + 1)
    if len(ids) < 20: return None
    ids = np.array(ids); Q = P[ids]; ii = np.round((Q[:, 0] - lo_[0]) / GS).astype(int); jj = np.round((Q[:, 1] - lo_[1]) / GS).astype(int)
    ok = (ii >= 0) & (ii < mx) & (jj >= 0) & (jj < my); ids, Q, ii, jj = ids[ok], Q[ok], ii[ok], jj[ok]
    hv = Q[:, 2] - zb[ii, jj]; ok = (hv > -3) & (hv < max(prot, 3) + 8); ids, ii, jj, hv = ids[ok], ii[ok], jj[ok], hv[ok]
    if len(hv) < 20: return None
    val, has, col = front_mean(ii * my + jj, hv, mx * my, Cp[ids])
    has = has.reshape(mx, my); hgt = fill(val.reshape(mx, my), has); col = np.stack([fill(col[:, i].reshape(mx, my), has) for i in range(3)], -1)
    hgt = np.clip(gaussian_filter(median_filter(hgt, MED), SIG), 0, None); col = gaussian_filter(col, (1, 1, 0))
    bnd = binary_dilation(inside, np.ones((3, 3), bool)) & ~inside; S = inside | bnd
    top = -np.ones((mx, my), int); top[S] = np.arange(S.sum()); nt = int(S.sum())
    bot = top.copy(); bot[inside] = nt + np.arange(inside.sum())             # 가장자리 점은 위·아래 공유 → 닫힌 입체
    XY = np.stack([gx[S], gy[S]], 1); bi = bnd[S]
    XY[bi], _ = closest_on_polys(XY[bi], polys)                              # 가장자리 점은 그린 선 위로
    zbS = ZW(XY); Zt = zbS + np.where(bi, 0.0, hgt[S])
    Vt = np.column_stack([XY, Zt]); Vb = np.column_stack([gx[inside], gy[inside], zb[inside]])
    a, b, c, d = top[:-1, :-1], top[1:, :-1], top[1:, 1:], top[:-1, 1:]
    q = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0) & (inside[:-1, :-1] | inside[1:, :-1] | inside[1:, 1:] | inside[:-1, 1:])
    ba, bb, bc, bd = bot[:-1, :-1][q], bot[1:, :-1][q], bot[1:, 1:][q], bot[:-1, 1:][q]
    Ft = np.concatenate([np.stack([a[q], b[q], c[q]], 1), np.stack([a[q], c[q], d[q]], 1)])
    Fb = np.concatenate([np.stack([ba, bc, bb], 1), np.stack([ba, bd, bc], 1)])
    Vall = np.concatenate([Vt, Vb]); Fall = np.concatenate([Ft, Fb]); Call = np.concatenate([col[S], col[inside] * 0.8])
    Fall = Fall[trimesh.Trimesh(Vall, Fall, process=False).area_faces > 1e-6]  # 가장자리 점 두 개가 붙어 생긴 납작한 면 제거
    return Vall, Fall, Call, float(np.percentile(hgt[inside], 98))


res = {}; nuser = nauto = nlow = 0
for h in holds_J["holds"]:
    k = int(h["hold_id"][1:]); r = height_hold(OUTL[k][0], h.get("protrusion_cm") or 5) if k in OUTL else None
    if r is None: res[k] = ("low", None, None); nlow += 1; continue
    res[k] = ("hf", r, OUTL[k]); nuser += OUTL[k][1] == "user"; nauto += OUTL[k][1] == "auto"
print("외곽선대로 만든 홀드: 그린 것", nuser, "/ 자동 윤곽", nauto, "/ 기존 면 그대로", nlow, flush=True)


# ---- 4) 저장 (parts, 전체, 라벨, JSON)
def mk(Vx, Fx, Cx):
    u = np.unique(Fx); mp = -np.ones(len(Vx), int); mp[u] = np.arange(len(u))
    m_ = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vx[u]), o3d.utility.Vector3iVector(mp[Fx]))
    m_.vertex_colors = o3d.utility.Vector3dVector(np.clip(Cx[u], 0, 1)); m_.compute_vertex_normals(); return m_


for f in os.listdir(D + "parts"): os.remove(D + "parts/" + f)
o3d.io.write_triangle_mesh(D + "parts/wall.ply", wm, write_ascii=False)
allV, allF, allC, allL = [np.asarray(wm.vertices)], [np.asarray(wm.triangles)], [np.asarray(wm.vertex_colors)], [np.zeros(len(wm.triangles), np.int16)]
off = len(allV[0]); nwt = 0
for h in holds_J["holds"]:
    k = int(h["hold_id"][1:]); kind, r, pl = res[k]; n = np.array(h["wall_normal"], float)
    h.pop("outline_cm_auto", None)
    if kind == "low": mm = mk(V, F[lab == k], Cv); h["outline_source"] = None
    else:
        mm = mk(r[0], r[1], r[2]); nwt += trimesh.Trimesh(np.asarray(mm.vertices), np.asarray(mm.triangles), process=False).is_watertight
        h["outline_source"] = pl[1]; h["protrusion_cm"] = round(r[3], 1)
        if pl[1] == "auto": h["outline_cm_auto"] = [[[round(x, 2) for x in p] for p in pp] for pp in pl[0]]
    o3d.io.write_triangle_mesh(D + h["file"], mm, write_ascii=False)
    X = np.asarray(mm.vertices); e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    h.update(center_cm=np.round(X.mean(0), 2).tolist(), bbox_min_cm=np.round(X.min(0), 2).tolist(), bbox_max_cm=np.round(X.max(0), 2).tolist(),
             width_cm=round(float(np.ptp(X @ e1)), 1), height_cm=round(float(np.ptp(X @ e2)), 1), n_tris=int(len(mm.triangles)),
             mesh_detail="outline_heightfield" if kind == "hf" else "lowres")
    allV.append(X); allF.append(np.asarray(mm.triangles) + off); allC.append(np.asarray(mm.vertex_colors)); allL.append(np.full(len(mm.triangles), k, np.int16))
    off += len(X)
full = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.concatenate(allV)), o3d.utility.Vector3iVector(np.concatenate(allF)))
full.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(allC)); full.compute_vertex_normals()
o3d.io.write_triangle_mesh(D + "wall_cm_full.ply", full, write_ascii=False); np.save(D + "face_hold_label.npy", np.concatenate(allL))
W = holds_J["wall"]
W["mesh_note"] = (f"벽은 원본 점구름으로 만든 매끈한 면(홀드 자리는 주변 벽으로 메움), 약 {len(wm.triangles) // 1000}k 삼각형. "
                  f"홀드는 정면 외곽선 안을 {GS}cm 격자로 채운 높이면 + 바닥면(그 자리 벽면)으로 막은 입체(가장자리에 작은 틈이 있을 수 있음): 가장자리 = 외곽선, 벽에 딱 붙음. "
                  f"정면 높이면이라 홀드 아래로 파인 부분(언더컷)은 표현 안 됨")
W["n_tris_wall"] = int(len(wm.triangles)); W["n_tris_holds"] = int(sum(h["n_tris"] for h in holds_J["holds"]))
json.dump(holds_J, open(D + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for P_ in json.load(open(D + "sim_export/problems.json", encoding="utf-8"))["problems"]:
    tg = set(P_["target_hold_ids"])
    json.dump(dict(problem=P_, wall=W, holds=[dict(hold_id=h["hold_id"], role="target" if h["hold_id"] in tg else "notTarget",
                                                   **{k: v for k, v in h.items() if k != "hold_id"}) for h in holds_J["holds"]]),
              open(D + f"sim_export/problems/{P_['problem_id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장: 벽", W["n_tris_wall"], "삼각형, 홀드", W["n_tris_holds"], "삼각형, 닫힌 입체", nwt, "/", nuser + nauto)
for h in holds_J["holds"]:
    if h["problem_ids"]: print(h["hold_id"], h["source_id"], h["outline_source"], "면", h["n_tris"], "가로", h["width_cm"], "세로", h["height_cm"], "돌출", h["protrusion_cm"])
