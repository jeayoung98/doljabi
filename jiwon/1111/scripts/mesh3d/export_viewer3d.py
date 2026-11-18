"""final/ → 3D 보기·문제 편집(problem_viewer3d.html) 데이터: final/viewer3d.bin + viewer3d.json
- 벽(parts/wall.ply) + 홀드(parts/H###.ply, 브라우저용으로 BUDGET 삼각형까지 줄임)
- 꼭짓점마다 위치(f32×3) · 색(u8×3) · 홀드 번호(u16, 0=벽) · 돌출(f32, 벽면에서 cm)
- 화면에 쓸 메시: 기본은 예전 '벽 3D 돌출 보기'(viewer_relief/wall_relief.html)의 메시 그대로 (11/11 사용자가 이 메시로 보겠다고 함).
    그 메시는 좌표 원점이 조금 달라서 final 메시에 ICP 로 맞춘 뒤, 꼭짓점마다 가장 가까운 final 면의 홀드 번호·색을 받아 옴.
    VIEW_RELIEF=none 이면 final 메시(parts/)를 그대로 씀. VIEW_RELIEF=<html 경로> 로 다른 파일 지정
사용: python export_viewer3d.py [final 폴더]
"""
import json, os, sys, numpy as np, open3d as o3d, cv2
from scipy.interpolate import LinearNDInterpolator

D = (sys.argv[1] if len(sys.argv) > 1 else "out/mesh3d/bkred_1102/final").rstrip("/\\") + "/"
BUDGET = int(os.environ.get("VIEW_TRIS", 900_000))
J = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8")); H = J["holds"]
PJ = json.load(open(D + "sim_export/problems.json", encoding="utf-8"))["problems"]

wm = o3d.io.read_triangle_mesh(D + "parts/wall.ply"); Vw = np.asarray(wm.vertices)
zw = LinearNDInterpolator(Vw[:, :2], Vw[:, 2])
tot = sum(h["n_tris"] for h in H); ratio = min(1.0, (BUDGET - len(wm.triangles)) / max(tot, 1))
Vs, Cs, Ls, Fs = [Vw], [np.asarray(wm.vertex_colors)], [np.zeros(len(Vw), np.uint16)], [np.asarray(wm.triangles)]
off = len(Vw); meta = []
FO = json.load(open(D + "front_outlines.json", encoding="utf-8")) if os.path.exists(D + "front_outlines.json") else {}   # 외곽선 없는 홀드는 정면 윤곽으로
for h in H:
    if not (h.get("outline_cm") or h.get("outline_cm_auto")) and FO.get(h["hold_id"], {}).get("polys_cm"):
        h["outline_cm_auto"] = [p for p in FO[h["hold_id"]]["polys_cm"] if len(p) >= 3]
OL = {h["hold_id"]: [np.array(p, float) for p in (h.get("outline_cm") or h.get("outline_cm_auto") or [])] for h in H}
area = lambda ps: sum(abs(cv2.contourArea(p.astype(np.float32))) for p in ps)


def own_point(h):
    """문제 소속을 기록할 점: 이 홀드 외곽선 안이면서 위에 붙은 더 작은 홀드와 안 겹치는, 가장 안쪽 점"""
    ps = OL[h["hold_id"]]
    if not ps: return None
    allp = np.concatenate(ps); lo = allp.min(0) - 1; sh = np.ceil((allp.max(0) + 1 - lo) / 0.5).astype(int) + 1
    mk = np.zeros((sh[1], sh[0]), np.uint8); cv2.fillPoly(mk, [np.round((p - lo) / 0.5).astype(np.int32) for p in ps], 1)
    a0 = area(ps)
    for hid, qs in OL.items():
        if hid == h["hold_id"] or not qs or area(qs) >= a0: continue
        q = np.concatenate(qs)
        if (q.max(0) < lo).any() or (q.min(0) > lo + sh * 0.5).any(): continue
        cv2.fillPoly(mk, [np.round((p - lo) / 0.5).astype(np.int32) for p in qs], 0)
    if mk.sum() == 0: return None
    dt = cv2.distanceTransform(mk, cv2.DIST_L2, 5); j, i = np.unravel_index(np.argmax(dt), dt.shape)
    return [round(float(lo[0] + i * 0.5), 2), round(float(lo[1] + j * 0.5), 2)]

for h in H:
    k = int(h["hold_id"][1:]); m = o3d.io.read_triangle_mesh(D + h["file"])
    if ratio < 1 and len(m.triangles) > 600: m = m.simplify_quadric_decimation(max(300, int(len(m.triangles) * ratio)))
    m.remove_unreferenced_vertices(); X = np.asarray(m.vertices)
    if len(X) == 0: continue
    Vs.append(X); Cs.append(np.asarray(m.vertex_colors) if m.has_vertex_colors() else np.full((len(X), 3), .6))
    Ls.append(np.full(len(X), k, np.uint16)); Fs.append(np.asarray(m.triangles) + off); off += len(X)
    pr = X[:, 2] - np.nan_to_num(zw(X[:, :2]), nan=float(np.median(X[:, 2])))
    top = X[np.argmax(pr)]
    meta.append(dict(k=k, hold_id=h["hold_id"], source_id=h["source_id"], color=h["color"], hold_type=h.get("hold_type"),
                     is_volume=h.get("is_volume"), problem_ids=h["problem_ids"], width_cm=h["width_cm"], height_cm=h["height_cm"],
                     protrusion_cm=h["protrusion_cm"], center_cm=h["center_cm"], pt_cm=own_point(h) or [round(float(top[0]), 2), round(float(top[1]), 2)],
                     outline=h.get("outline_cm") or h.get("outline_cm_auto") or None, outline_source=h.get("outline_source")))
V = np.concatenate(Vs).astype(np.float32); C = (np.clip(np.concatenate(Cs), 0, 1) * 255).astype(np.uint8)
L = np.concatenate(Ls); F = np.concatenate(Fs).astype(np.uint32)
P = (V[:, 2] - np.nan_to_num(zw(V[:, :2]), nan=0)).astype(np.float32); P[L == 0] = 0
# ---- 화면용 메시를 예전 돌출 보기 html 의 메시로 바꿈
RELIEF = os.environ.get("VIEW_RELIEF") or os.path.join(os.path.dirname(D.rstrip("/")), "viewer_relief", "wall_relief.html")
src_mesh = "final"
if RELIEF != "none" and os.path.exists(RELIEF):
    import base64, trimesh
    from scipy.spatial import cKDTree
    t = open(RELIEF, encoding="utf-8").read(); i0 = t.index("window.RELIEF = ") + len("window.RELIEF = "); RJ = json.loads(t[i0:t.index(";</script>", i0)])
    rp = np.frombuffer(base64.b64decode(RJ["pos"]), np.float32).reshape(-1, 3).astype(float); ri = np.frombuffer(base64.b64decode(RJ["idx"]), np.uint32).reshape(-1, 3)
    rprot = np.frombuffer(base64.b64decode(RJ["prot"]), np.float32)
    fm = trimesh.load(D + "wall_cm_full.ply", process=False); flab = np.load(D + "face_hold_label.npy")
    Sp, fi = trimesh.sample.sample_surface(fm, 2_500_000, seed=0)
    tg = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Sp)); tg.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3, max_nn=30))
    T = np.eye(4); T[:3, 3] = (Sp.min(0) + Sp.max(0)) / 2 - (rp.min(0) + rp.max(0)) / 2      # 원점 차이부터
    sc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rp[::3]))
    for thr in (15, 6, 2.5):
        rg = o3d.pipelines.registration.registration_icp(sc, tg, thr, T, o3d.pipelines.registration.TransformationEstimationPointToPlane()); T = rg.transformation
    TF_ = os.path.join(os.path.dirname(D.rstrip("/")), "relief_align_T.npy")     # 맞춤값은 한 번 정하면 고정: final 메시가 바뀔 때마다 다시 맞추면 전체가 조금씩 밀려 고친 자리가 어긋남
    if os.path.exists(TF_): T = np.load(TF_)
    else: np.save(TF_, np.asarray(T))
    rp = rp @ T[:3, :3].T + T[:3, 3]; dd, jj = cKDTree(Sp).query(rp)
    print(f"예전 돌출 보기 메시: 꼭짓점 {len(rp)} 삼각형 {len(ri)} → final 좌표에 맞춤 (이동 {np.round(T[:3, 3], 1)}cm, 겹침 {rg.fitness:.2f}, 거리 중앙 {np.median(dd):.2f}cm)")
    V = rp.astype(np.float32); F = ri.astype(np.uint32)
    L = np.where(dd < 3.0, flab[fi[jj]], 0).astype(np.uint16)
    C = np.asarray(fm.visual.vertex_colors[:, :3])[fm.faces[fi[jj], 0]].astype(np.uint8)
    P = rprot.astype(np.float32).copy(); src_mesh = "relief"
    CF_ = os.path.join(os.path.dirname(D.rstrip("/")), "relief_colors_1102-01.u8")   # 색도 한 번 정하면 고정: 뽑을 때마다 final 메시에서 다시 받아 오면 색이 조금씩 번짐
    if os.path.exists(CF_) and os.path.getsize(CF_) == C.size: C = np.fromfile(CF_, np.uint8).reshape(-1, 3).copy()
    else: C.tofile(CF_)
    from matplotlib.path import Path as MPath
    for m_ in meta:                                              # 가까운 면으로 자리를 못 찾은 홀드: 정면 윤곽 안 + 벽에서 0.8cm 넘게 나온 꼭짓점
        if (L == m_["k"]).any() or not m_.get("outline"): continue
        ins = np.zeros(len(V), bool)
        for pl in m_["outline"]:
            if len(pl) >= 3: ins |= MPath(np.array(pl)).contains_points(V[:, :2])
        ins &= P > 0.8
        if ins.sum() >= 3: L[ins] = m_["k"]; print("  윤곽으로 자리 잡음:", m_["hold_id"], int(ins.sum()), "꼭짓점")
    if os.path.exists(D + "relief_vlabels.u16") and os.path.exists(D + "relief_applied.json"):   # 3D 편집에서 반영한 번호는 그대로 (경계 흔들림 없음)
        lv = np.fromfile(D + "relief_vlabels.u16", np.uint16)
        if len(lv) == len(L): L = lv.copy(); print("  홀드 번호: 반영된 꼭짓점별 번호 그대로 사용")
    import sys as _s; _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import json as _js
    BD_ = os.path.dirname(D.rstrip("/")); UF_ = os.path.join(BD_, "relief_reuse_1102-01.json"); EF_ = os.path.join(BD_, "relief_edit_labels_1102-01.u16"); keep_, prev_ = {}, {}
    Lc = L.copy()                                                     # 지금 번호 (화면에서 바꾼 것까지 들어 있음)
    if os.path.exists(UF_):                                           # 지난번에 '다시 만든 면'이 가져다 쓴 꼭짓점: 그 뒤 화면에서 사람이 바꾼 번호는 기억해 두고, 나머지는 원래 번호로
        for i_, (old_, shown_, usr_) in _js.load(open(UF_)).items():
            i_ = int(i_); prev_[i_] = old_
            if L[i_] != shown_ or usr_: keep_[i_] = int(L[i_])
            L[i_] = old_
    # 모양 고치기는 '고정 번호'로 적용한다. 지금 번호로 적용하면 화면에서 홀드 번호를 바꿀 때마다 턱 밑 다시 만들기 같은 고침이 다르게 계산돼 모양이 깨짐 (11/11 R6 에 부채꼴 덩어리)
    Le = np.fromfile(EF_, np.uint16) if os.path.exists(EF_) and os.path.getsize(EF_) == 2 * len(L) else L.copy()
    if not os.path.exists(EF_): Le.tofile(EF_)
    from relief_edits import apply_edits                              # 사람이 말한 대로 고친 모양 (relief_edits_1102-01.json)
    V2, P2, F2 = apply_edits(V, Le, P, os.environ.get("RELIEF_EDITS") or os.path.join(BD_, "relief_edits_1102-01.json"), F=F, collect=(col_ := {}))
    L = Lc.copy()
    for i_, old_ in prev_.items():                                    # 지난번에 가져다 썼던 꼭짓점: 사람이 안 바꿨으면 일단 원래 번호
        if i_ not in keep_: L[i_] = old_
    for key_ in ("relabel", "floor"):                                 # 틈 바닥 번호 바꾸기: 사람이 그 뒤에 바꾼 꼭짓점은 건드리지 않음 (고정 번호와 같은 것만)
        for it_ in (col_.get(key_, []) if key_ == "relabel" else [(col_.get("floor", []), 0)]):
            ix_ = np.unique(np.array(it_[0], int))
            if len(ix_): ix_ = ix_[L[ix_] == Le[ix_]]; L[ix_] = it_[1]
    rec_ = {}
    for idx_, lb_ in col_.get("reuse", []):
        for i_ in idx_: rec_[int(i_)] = [int(Le[i_]), int(keep_.get(int(i_), lb_)), int(i_) in keep_]
    for i_, (old_, shown_, usr_) in rec_.items(): L[i_] = shown_
    _js.dump(rec_, open(UF_, "w"))
    for f_ in (D + "relief_vlabels.u16", os.path.join(BD_, "relief_labels_1102-01.u16")):   # 보관본·화면 저장본에도 같은 번호
        if os.path.exists(f_) and os.path.getsize(f_) == 2 * len(L): L.astype(np.uint16).tofile(f_)
    print("  다시 만든 면이 쓴 꼭짓점", len(rec_), "개 (사람이 바꾼 번호 유지", sum(1 for v_ in rec_.values() if v_[2]), "개), 고정 번호와 지금 번호가 다른 꼭짓점", int((Lc != Le).sum()), "개")
    for idx_, rgb_ in col_.get("color", []): C[np.array(idx_, int)] = rgb_            # 새로 만든 면의 꼭짓점 색 (다른 곳에서 가져다 쓴 꼭짓점이라 원래 색이 엉뚱함)
    V = V2.astype(np.float32); P = P2.astype(np.float32); F = F2.astype(np.uint32)   # 면을 떼고 막는 고침도 있음
    np.savez_compressed(D + "relief_mesh.npz", V=V, F=F, C=C, P=P, L=L)   # apply_relief.py 가 이 메시에서 sim 파일을 뽑음
    got = set(np.unique(L).tolist()); miss = [m_["hold_id"] for m_ in meta if m_["k"] not in got]
    if miss: print("  이 메시에서 자리를 못 찾은 홀드", len(miss), "개:", miss[:20])
pad = lambda b: b + b"\0" * (-len(b) % 4)
parts, offs, o = [V.tobytes(), pad(C.tobytes()), pad(L.tobytes()), P.tobytes(), F.tobytes()], [], 0
for b in parts: offs.append(o); o += len(b)
open(D + "viewer3d.bin", "wb").write(b"".join(parts))
json.dump(dict(title=f"{J['wall'].get('gym', '')} {J['wall'].get('name', '')}".strip(), wall_id=J["wall"]["wall_id"], n=len(V), m=len(F),
               offsets=dict(pos=offs[0], col=offs[1], lab=offs[2], prot=offs[3], idx=offs[4]),
               bounds=[V.min(0).round(1).tolist(), V.max(0).round(1).tolist()], prot_p95=float(np.percentile(P[L > 0], 95)) if (L > 0).any() else 10,
               holds=meta, problems=PJ, mesh_source=src_mesh, base_sig=__import__("hashlib").md5(L.tobytes()).hexdigest()[:12],   # 기본 홀드 번호가 같으면 같은 서명 (모양만 고친 내보내기는 그대로)
               build_id=(open(D + "build_id.txt").read().strip() if os.path.exists(D + "build_id.txt") else "0"),   # 다시 만들기(홀드 번호 새로 매김)마다 바뀜
               ops_baked=(json.load(open(D + "relief_applied.json"))["n_ops"] if os.path.exists(D + "relief_applied.json") else 0)),   # 3D 고침 중 이미 final 에 들어간 개수
          open(D + "viewer3d.json", "w", encoding="utf-8"), ensure_ascii=False)
print("3D 보기 데이터: 꼭짓점", len(V), "삼각형", len(F), f"({os.path.getsize(D + 'viewer3d.bin') / 2**20:.1f} MB), 홀드", len(meta))
