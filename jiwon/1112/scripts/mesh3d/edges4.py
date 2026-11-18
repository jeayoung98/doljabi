"""추가분 1: 4번 벽 빨강 문제 홀드의 '모서리' — 두 면이 만나는 선과, 그 모서리를 감아 당기는 방향. 메시에서 자동, 사람 손 없음.
  ★ 이미 전달한 폴더(final_wall4)와 zip 은 읽기만 한다. 결과는 따로 final_wall4_addendum1_edges/ 에만 쓴다 (zip 은 zip_edges4.py).
  왜: 전달한 데이터에는 당기기 = 사람이 그은 입구, 누르기 = 넓은 면만 있다. 볼륨(R9, R4)처럼 턱이 없는 홀드도 모서리를 감아 옆면을 누르면 당길 수 있는데 그 정보가 없었다.
  ★ 홀드 메시는 벽 표면에서 잘라 '벽 위로 올라온 부분'만 쓴다 (wallclip.py). 4번 벽은 홀드 높이를 맞추려고 조각을 벽 속으로 밀어 넣어 둔 것이라, 벽 속 부분을 넣으면 없는 면·모서리가 생긴다.
  하는 일 (홀드마다):
    1. 겉면 전체를 보는 방향이 비슷한 면으로 나눈다 (전달분 push_faces 와 같은 방식. 다만 벽 쪽을 보는 뒷면도 넣고(facing "back"), 모든 삼각형을 가장 가까운 면에 붙인 뒤 얼룩을 지운다)
    2. 맞닿은 두 면의 경계를 따라가는 선 = 모서리. 선의 점들, 길이, 두 면이 꺾인 각, 둥근 정도, 볼록한지
    3. 잡을 수 있는지는 두 각으로 가른다 (둘 다 전달분의 손 마찰 μ = 0.70 에서 나옴. 마찰로 버티는 각 = atan μ = 35°)
       - 감아 당기기 (면과 벽의 각): 손가락이 모서리를 넘어가 건너편 면(hook_face)을 누른다 → 당기는 방향 = 그 면의 push_dir.
         건너편 면이 벽에서 90° - 35° = 55° 넘게 서 있어야 벽과 나란히 당겨도 안 미끄러진다. 90° 를 넘으면(벽 쪽으로 꺾여 들어감) 마찰 없이도 걸린다 (hook_kind "incut")
       - 맞잡기·핀치 (면끼리의 각): 두 면을 양쪽에서 맞누른다. 두 면이 180° - 2×35° = 110° 넘게 꺾여 있어야 한다 (그보다 완만하면 누를수록 빠진다)
       - 크기 조건: 모서리가 벽에서 2cm 넘게 떠 있고, 길이 4cm, 손가락이 들어갈 깊이 2cm (정한 값)
  계수는 새로 만들지 않는다. 버티는 정도는 전달분의 마찰 모델(손 마찰, tan θ ≤ μ)로 계산한다.
사용: python scripts/mesh3d/edges4.py
"""
import json, os, sys, time
import numpy as np, trimesh, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wallclip import WallSurface, clip_above
from PIL import Image, ImageDraw, ImageFont

B = "out/mesh3d/bkred_1102/"; D = B + "final_wall4/"; OUT = B + "final_wall4_addendum1_edges/"; PID = "1102-01-P2"; BASEZIP = "1102-01_4번벽_빨강문제_시뮬전달.zip"; REV = B + "final_wall4_addendum1_edges_review/"
P = json.load(open(D + f"sim_export/problems/{PID}.json", encoding="utf-8")); wall = P["wall"]; up = np.array(wall["floor_plane"]["normal"], float); up /= np.linalg.norm(up); g = -up
MU = float(wall["friction"]["hand"]["static"]); CONE_MU = float(np.degrees(np.arctan(MU)))      # 손 마찰 0.70 → 마찰로 버티는 각 35.0°
PULL_WALL_ANGLE = round(90 - CONE_MU, 1)        # 감아 당기기: 건너편 면이 벽에서 이 각(55°) 넘게 서 있어야 함  ← 면과 벽의 각
PINCH_FOLD_ANGLE = round(180 - 2 * CONE_MU, 1)  # 맞잡기(핀치): 두 면이 이 각(110°) 넘게 꺾여 있어야 함             ← 면끼리의 각
RULE = dict(cone_deg=30, assign_deg=60, min_face_area_ratio=0.04, min_face_area_cm2=8, min_edge_angle_deg=40, min_edge_len_cm=4.0, max_edges_per_face_pair=2,
            hand_friction=MU, friction_cone_deg=round(CONE_MU, 1), pull_min_hook_wall_angle_deg=PULL_WALL_ANGLE, pinch_min_fold_angle_deg=PINCH_FOLD_ANGLE, min_depth_cm=2.0, min_height_cm=2.0, min_grab_len_cm=4.0, min_back_gap_cm=2.0, clip="벽 표면에서 잘라 벽 위 부분만 씀")
WS = WallSurface(D + wall["mesh_wall"]); CUT = {}
ICO = trimesh.creation.icosphere(subdivisions=2).vertices; ICO = ICO / np.linalg.norm(ICO, axis=1, keepdims=True)
ang = lambda x, y: float(np.degrees(np.arccos(np.clip(np.dot(x, y), -1, 1)))); cosd = lambda d: np.cos(np.radians(d)); r3 = lambda v: np.round(np.asarray(v, float), 3).tolist(); r2 = lambda v: np.round(np.asarray(v, float), 2).tolist()
FACE = [("front", "앞면", (205, 201, 192)), ("up", "윗면", (45, 115, 235)), ("left", "왼쪽 옆면", (55, 170, 90)), ("right", "오른쪽 옆면", (245, 150, 35)), ("down", "밑면", (220, 55, 70)), ("back", "뒷면", (120, 90, 150))]
FKO = {k: ko for k, ko, _ in FACE}; FCOL = {k: c for k, _, c in FACE}


def facing_idx(N, wn):      # 전달분 push_faces 와 같은 규칙 + 벽 쪽을 보는 면은 back
    N = np.atleast_2d(N); v = up - (up @ wn) * wn; v /= np.linalg.norm(v); r = np.cross(v, wn)
    out = np.where(N @ r < 0, 2, 3); t = N @ up; out[t > cosd(60)] = 1; out[t < cosd(120)] = 4; out[(N @ wn) > cosd(45)] = 0; out[(N @ wn) < -0.2] = 5
    return out


def oriented(path, wn, wp):  # 전달분과 같은 면 방향 바로잡기
    m0 = trimesh.load(path, process=False); V0, F0 = np.asarray(m0.vertices), np.asarray(m0.faces); a0 = float(m0.area)
    for _ in range(2): V0, F0 = clip_above(V0, F0, WS.sd(V0))      # ★ 벽 위로 올라온 부분만. 홀드는 높이를 맞추려고 벽 속으로 밀어 넣어 둔 것이라 벽 속 부분은 실제로 없는 모양
    m = trimesh.Trimesh(V0, F0, process=True); CUT[path] = 1 - float(m.area) / a0
    try: trimesh.repair.fix_winding(m)
    except Exception: pass
    F = np.asarray(m.faces).copy(); V = np.asarray(m.vertices); core = V.mean(0) - ((V.mean(0) - wp) @ wn) * wn
    tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); A = np.linalg.norm(fn, axis=1) / 2; fn /= (2 * A[:, None] + 1e-12); fc = tri.mean(1); outw = ((fc - core) * fn).sum(1) > 0
    adj = np.asarray(m.face_adjacency); lab = trimesh.graph.connected_component_labels(adj, node_count=len(F)) if len(adj) else np.zeros(len(F), int)
    for c in np.unique(lab):
        s = lab == c
        if A[s][outw[s]].sum() < 0.5 * A[s].sum(): fn[s] *= -1
    return V, F, fc, A, fn, adj, np.asarray(m.face_adjacency_edges)


def split_faces(fc, A, fn, adj, adje_, V_):
    un = np.ones(len(A), bool); tot = A.sum(); Dk = []
    for _ in range(8):
        if not un.any(): break
        S = ((fn[un] @ ICO.T) > cosd(25)).T @ A[un]; j = int(np.argmax(S)); d = ICO[j]
        if S[j] < max(RULE["min_face_area_cm2"], RULE["min_face_area_ratio"] * tot): break
        for _ in range(3):
            s = un & ((fn @ d) > cosd(RULE["cone_deg"]))
            if not s.any(): break
            d = (fn[s] * A[s, None]).sum(0); d /= np.linalg.norm(d)
        s = un & ((fn @ d) > cosd(RULE["cone_deg"]))
        if not s.any() or A[s].sum() < max(RULE["min_face_area_cm2"], RULE["min_face_area_ratio"] * tot): break
        Dk.append(d); un &= ~s
    Dk = np.array(Dk); K = len(Dk); dots = fn @ Dk.T; lab = np.argmax(dots, 1); lab[dots.max(1) < cosd(RULE["assign_deg"])] = -1     # 모든 삼각형을 가장 가까운 면에 (60° 넘게 벗어나면 어느 면도 아님)
    for _ in range(4):                                     # 얼룩 지우기: 이웃 삼각형들의 다수결 (자기 표는 1.5)
        cnt = np.zeros((len(A), K + 1)); np.add.at(cnt, (adj[:, 0], lab[adj[:, 1]] + 1), 1.0); np.add.at(cnt, (adj[:, 1], lab[adj[:, 0]] + 1), 1.0); cnt[np.arange(len(A)), lab + 1] += 1.5; lab = np.argmax(cnt, 1) - 1
    # 맞닿아 있고 방향 차이가 작은(40° 미만) 면은 한 면으로 합친다 — 모서리를 깎은 좁은 띠가 따로 면이 되어 진짜 모서리를 가리는 것을 막음
    par = list(range(K)); find = lambda x: x if par[x] == x else find(par[x]); la, lb = lab[adj[:, 0]], lab[adj[:, 1]]; el = np.linalg.norm(V_[adje_[:, 0]] - V_[adje_[:, 1]], axis=1)
    for i in range(K):
        for j in range(i + 1, K):
            s = ((la == i) & (lb == j)) | ((la == j) & (lb == i))
            if el[s].sum() >= RULE["min_edge_len_cm"] and ang(Dk[i], Dk[j]) < RULE["min_edge_angle_deg"]: par[find(j)] = find(i)
    roots = sorted({find(k) for k in range(K)}); gid = np.array([roots.index(find(k)) for k in range(K)] + [-1]); lab = gid[lab]; G = len(roots)
    Dg = np.array([(fn[lab == k] * A[lab == k, None]).sum(0) for k in range(G)]); Dg /= np.linalg.norm(Dg, axis=1, keepdims=True)
    order = np.argsort([-A[lab == k].sum() for k in range(G)]); lut = -np.ones(G + 1, int); lut[order] = np.arange(G); return Dg[order], lut[lab]


def chains(vp, V):
    """경계 선분들(꼭짓점 번호 쌍) → 이어진 선들. 각 선 = 순서대로 놓인 꼭짓점 번호"""
    nb = {}
    for a_, b_ in vp: nb.setdefault(int(a_), []).append(int(b_)); nb.setdefault(int(b_), []).append(int(a_))
    seen, out = set(), []
    for s0 in nb:
        if s0 in seen: continue
        comp, st = [], [s0]; seen.add(s0)
        while st:
            x = st.pop(); comp.append(x)
            for y in nb[x]:
                if y not in seen: seen.add(y); st.append(y)
        ends = [x for x in comp if len(nb[x]) == 1]; cur = ends[0] if ends else comp[0]; path, used = [cur], {cur}
        while True:
            nx = [y for y in nb[cur] if y not in used]
            if not nx: break
            cur = nx[0]; used.add(cur); path.append(cur)
        if len(path) > 2: out.append(path)
    return out


res, draw = {}, []
for h in sorted((h for h in P["holds"] if h["role"] == "target"), key=lambda h: -(np.array(h["center_cm"]) @ up)):
    wn = np.array(h["wall_normal"], float); wn /= np.linalg.norm(wn); wp = np.array(h["wall_point_cm"], float)
    v_ax = up - (up @ wn) * wn; v_ax /= np.linalg.norm(v_ax); r_ax = np.cross(v_ax, wn)      # 벽을 정면에서 볼 때 위쪽·오른쪽
    V, F, fc, A, fn, adj, adje = oriented(D + h["file"], wn, wp); Dk, lab = split_faces(fc, A, fn, adj, adje, V); faces = []
    for k, d in enumerate(Dk):
        s = lab == k; ar = float(A[s].sum()); c = (fc[s] * A[s, None]).sum(0) / max(ar, 1e-9)
        base = [i for i, pf in enumerate(h.get("push_faces", [])) if ang(pf["normal"], d) < 20.0]      # 전달분 push_faces 가운데 이 면과 방향이 20° 안인 것들의 번호 (없으면 []: 뒷면이거나 전달분에서 작아서 빠진 면)
        faces.append(dict(index=k, facing=FACE[int(facing_idx(d, wn)[0])][0], normal=r3(d), push_dir=r3(-d), area_cm2=round(ar, 1), tilt_deg=round(ang(d, up), 1), wall_angle_deg=round(ang(d, wn), 1), center_cm=r2(c), base_push_face_indices=base))
    la, lb = lab[adj[:, 0]], lab[adj[:, 1]]; edges = []
    for i in range(len(Dk)):
        for j in range(i + 1, len(Dk)):
            sel = np.where(((la == i) & (lb == j)) | ((la == j) & (lb == i)))[0]; th = ang(Dk[i], Dk[j])
            if not len(sel) or th < RULE["min_edge_angle_deg"]: continue
            pair_of = {tuple(sorted(map(int, adje[q]))): q for q in sel}; cand = []
            for path in chains(adje[sel], V):
                Pp = V[path]; seg = np.linalg.norm(np.diff(Pp, axis=0), axis=1); length = float(seg.sum())
                if length >= RULE["min_edge_len_cm"]: cand.append((length, path, Pp, seg))
            for length, path, Pp, seg in sorted(cand, key=lambda x: -x[0])[:RULE["max_edges_per_face_pair"]]:
                cum = np.concatenate([[0], np.cumsum(seg)]); samp = np.linspace(0, length, int(min(16, max(3, length // 2 + 2)))); pts = np.stack([np.interp(samp, cum, Pp[:, q]) for q in range(3)], 1)
                raw_len = length; length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())      # 삼각형 경계는 들쭉날쭉해서 길게 나옴 → 고르게 뽑은 점들을 이은 길이를 모서리 길이로
                qs = [pair_of[tuple(sorted((path[n], path[n + 1])))] for n in range(len(path) - 1) if tuple(sorted((path[n], path[n + 1]))) in pair_of]; f1, f2 = adj[qs, 0], adj[qs, 1]
                convex = bool(np.mean(((fc[f2] - fc[f1]) * fn[f1]).sum(1) < 0) > 0.5) if len(qs) else False
                near = np.where((lab == i) | (lab == j))[0]; dn = np.linalg.norm(fc[near][:, None, :] - pts[None], axis=2).min(1)
                band = near[(dn < 4.0) & ((fn[near] @ Dk[i]) < cosd(15)) & ((fn[near] @ Dk[j]) < cosd(15))]; rad = float(A[band].sum() / max(length, 1.0) / np.radians(max(th - 30, 10)))    # 모서리 둘레의 '어느 면도 아닌 띠'의 폭 ÷ 그 띠가 도는 각
                pulls = []; height = float(np.median(WS.sd(pts)))      # 모서리가 벽 표면에서 떠 있는 높이
                def room(k_):   # 손가락이 들어갈 깊이 = 그 면이 모서리에서 (모서리에 수직인 쪽으로) 얼마나 이어지는지. 모서리 양 끝 너머로 이어진 부분은 세지 않음 → 홀드가 벽에서 조금만 나와 있으면 이 값이 작다
                    sh = np.where(lab == k_)[0]
                    if not len(sh): return 0.0
                    dd = np.linalg.norm(fc[sh][:, None, :] - pts[None], axis=2); ni = dd.argmin(1); ins = (ni > 0) & (ni < len(pts) - 1)
                    tg = pts[np.minimum(ni + 1, len(pts) - 1)] - pts[np.maximum(ni - 1, 0)]; tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; ov = fc[sh] - pts[ni]
                    ins &= np.abs((ov * tg).sum(1)) < 0.5 * (np.linalg.norm(ov, axis=1) + 1e-9)      # 모서리에 수직인 쪽으로 뻗은 부분만 (모서리를 따라 멀리 이어진 부분은 깊이가 아님)
                    return float(np.percentile(dd.min(1)[ins], 90)) if ins.any() else 0.0
                def gap(k_):    # 그 면과 벽 사이 틈: 모서리 근처(4cm 안)에서 그 면이 벽 표면에서 떠 있는 높이. 벽 쪽을 보는 면은 이 틈으로 손가락이 들어가야 함
                    sh = np.where(lab == k_)[0]
                    if not len(sh): return 0.0
                    nr = sh[np.linalg.norm(fc[sh][:, None, :] - pts[None], axis=2).min(1) < 4.0]
                    return float(np.median(WS.sd(fc[nr]))) if len(nr) else 0.0
                dep = {i: room(i), j: room(j)}; level = lambda d_: next(k_ for lim, k_ in ((1.5, "half"), (3.0, "one"), (5.5, "two"), (9.0, "finger"), (1e9, "hand")) if d_ < lim)
                size_why = [t_ for c_, t_ in ((height < RULE["min_height_cm"], "모서리가 벽에서 %.1fcm 밖에 안 나옴 (%.0fcm 미만)" % (height, RULE["min_height_cm"])), (length < RULE["min_grab_len_cm"], "모서리가 짧음 %.1fcm (%.0fcm 미만)" % (length, RULE["min_grab_len_cm"]))) if c_]
                for frm, hook in ((i, j), (j, i)):
                    wa = faces[hook]["wall_angle_deg"]
                    if not convex: continue
                    # 모서리 하나에 방향이 둘이다 (어느 쪽 면을 감느냐). 한쪽만 될 수 있으므로 둘 다 따로 판정해 적는다
                    depth = dep[hook]; dr = -Dk[hook]; ga = ang(dr, g); dx, dy = float(dr @ r_ax), float(dr @ v_ax)
                    dko = "벽 쪽으로 누름" if np.hypot(dx, dy) < 0.5 else ("오른쪽으로 당김" if dx > 0 else "왼쪽으로 당김") if abs(dx) >= abs(dy) else ("위로 당김(언더컷)" if dy > 0 else "아래로 당김")
                    # 감아 당기기 판정 = 면과 벽의 각: 건너편 면이 벽에서 PULL_WALL_ANGLE(= 90° - atan μ) 넘게 서 있어야 벽과 나란히 당겨도 안 미끄러짐
                    clr = gap(hook) if wa > 90 else None      # 벽 쪽을 보는 면(뒷면)은 벽과의 틈이 손가락 두께만큼 있어야 걸 수 있음
                    why = [t_ for c_, t_ in ((wa < PULL_WALL_ANGLE, "건너편 면이 벽에서 %.0f° 로 덜 섰음 (%.0f° 미만)" % (wa, PULL_WALL_ANGLE)), (depth < RULE["min_depth_cm"], "손가락이 들어갈 깊이가 얕음 %.1fcm (%.0fcm 미만)" % (depth, RULE["min_depth_cm"])),
                                             (clr is not None and clr < RULE["min_back_gap_cm"], "감는 면과 벽 사이 틈이 %.1fcm 뿐 (%.0fcm 미만)" % (clr or 0, RULE["min_back_gap_cm"]))) if c_] + size_why
                    pulls.append(dict(kind="pull", from_face=frm, hook_face=hook, dir=r3(dr), hook_wall_angle_deg=wa, hook_kind="incut" if wa >= 90 else "friction", need_friction_along_wall=round(float(min(99.0, 1 / np.tan(np.radians(max(wa, 0.6))))), 2) if wa < 90 else 0.0,
                                      hook_depth_cm=round(depth, 1), hook_gap_to_wall_cm=None if clr is None else round(clr, 1), reach_level=level(depth), hook_area_cm2=faces[hook]["area_cm2"], dir_vs_gravity_deg=round(ga, 1),
                                      dir_ko=dko, pull_capable=not why, why_not=why))
                # 맞잡기(핀치) 판정 = 면끼리의 각: 두 면이 PINCH_FOLD_ANGLE(= 180° - 2·atan μ) 넘게 꺾여야 양쪽에서 맞눌러도 안 빠짐
                pwhy = [t_ for c_, t_ in ((not convex, "오목한 모서리"), (th < PINCH_FOLD_ANGLE, "두 면이 %.0f° 꺾임 (%.0f° 미만)" % (th, PINCH_FOLD_ANGLE)), (min(dep.values()) < RULE["min_depth_cm"], "한쪽 면이 얕음 %.1fcm (%.0fcm 미만)" % (min(dep.values()), RULE["min_depth_cm"]))) if c_] + size_why
                edges.append(dict(faces=[i, j], a_cm=r2(pts[0]), b_cm=r2(pts[-1]), length_cm=round(length, 1), chord_cm=round(float(np.linalg.norm(pts[-1] - pts[0])), 1), raw_boundary_len_cm=round(raw_len, 1), path_cm=[r2(q) for q in pts],
                                  height_cm=round(height, 1), angle_deg=round(th, 1), round_cm=round(rad, 1), convex=convex, face_depth_cm=[round(dep[i], 1), round(dep[j], 1)],
                                  pinch_capable=not pwhy, pinch_why_not=pwhy, pinch_need_friction=round(float(np.tan(np.radians(max(0.0, (180 - th) / 2)))), 2), pulls=pulls))
    edges.sort(key=lambda e: -e["length_cm"])
    for n, e in enumerate(edges): e["edge_id"] = "%s-E%d" % (h["hold_id"], n + 1)
    edges = [dict(edge_id=e.pop("edge_id"), **e) for e in edges]
    res[h["hold_id"]] = dict(source_id=h.get("source_id"), surface=h.get("surface"), n_base_grips=len(h["grips"]), no_grip=bool(h.get("no_grip")), cut_below_wall_ratio=round(CUT[D + h["file"]], 3), faces=faces, edges=edges)
    draw.append((h, V, F, lab, faces, edges, wn, wp))
    os.makedirs(REV, exist_ok=True); np.savez_compressed(REV + h["hold_id"] + ".npz", V=V.astype(np.float32), F=F.astype(np.int32), lab=lab.astype(np.int16))      # 검수 툴(edges_review_build.py)이 쓰는 메시·면 번호. 추가분 zip 에는 안 들어감
    np_ = [(e, p) for e in edges for p in e["pulls"] if p["pull_capable"]]
    print("%-5s %-3s 면 %d개 · 모서리 %d개 · 맞잡을 수 있는 모서리 %d개 · 당길 수 있는 방향 %d개: %s" % (h["hold_id"], h.get("source_id") or "", len(faces), len(edges), sum(e["pinch_capable"] for e in edges), len(np_), ", ".join("%s %s(%s 감기, %dcm, 꺾임 %d°)" % (e["edge_id"].split("-")[-1], p["dir_ko"], FKO[faces[p["hook_face"]]["facing"]], round(e["length_cm"]), round(e["angle_deg"])) for e, p in np_)))

os.makedirs(OUT, exist_ok=True)
J = dict(addendum="edges", addendum_no=1, made_at=time.strftime("%Y-%m-%dT%H:%M:%S"), base=dict(zip=BASEZIP, folder="1102-01_wall4_final", wall_id=wall["wall_id"], problem_id=PID), units="cm", frame="전달분과 같은 벽 좌표", rules=RULE,
         note="전달분 파일은 바꾸지 않는다. hold_id 로 전달분의 holds 와 이어 붙여 쓴다. 계수는 새로 없고, 버티는 정도는 전달분의 wall.friction (손) 과 tan θ ≤ μ 로 계산", holds=res)
json.dump(J, open(OUT + f"edges_{PID}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---- 확인 그림: 색 = 면이 보는 쪽 (전달분 그림과 같은 색, 뒷면은 보라. 여기서는 '나눈 면'의 색). 굵은 검정 선 = 당길 수 있는 모서리, 가는 선 = 그 밖의 모서리. 화살표 = 당기는 방향
font = lambda s_: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if s_ > 15 else "C:/Windows/Fonts/malgun.ttf", s_); TW, TH = 400, 640; tiles = []
for h, V, F, lab, faces, edges, wn, wp in draw:
    v = up - (up @ wn) * wn; v /= np.linalg.norm(v); u = np.cross(v, wn); X = np.stack([(V - wp) @ u, (V - wp) @ v, (V - wp) @ wn], 1)
    lo, hi = X[:, :2].min(0) - 3, X[:, :2].max(0) + 3; s = 380 / max(hi - lo); Wp, Hp = int((hi[0] - lo[0]) * s), int((hi[1] - lo[1]) * s); img = np.full((Hp, Wp, 3), 246, np.uint8)
    px = np.stack([(X[:, 0] - lo[0]) * s, (hi[1] - X[:, 1]) * s], 1); pj = lambda q: (int(((np.asarray(q) - wp) @ u - lo[0]) * s), int((hi[1] - (np.asarray(q) - wp) @ v) * s))
    colf = [FCOL[f["facing"]] for f in faces]
    for f in np.argsort(X[F].mean(1)[:, 2]): cv2.fillConvexPoly(img, px[F[f]].round().astype(np.int32), colf[lab[f]] if lab[f] >= 0 else (236, 236, 236))
    lines = []
    for e in edges:
        cap = [p for p in e["pulls"] if p["pull_capable"]]; pts = np.array([pj(q) for q in e["path_cm"]], np.int32).reshape(-1, 1, 2); on = bool(cap) or e["pinch_capable"]
        cv2.polylines(img, [pts], False, (255, 255, 255), 7 if on else 3, cv2.LINE_AA); cv2.polylines(img, [pts], False, (15, 15, 15) if on else (110, 110, 110), 4 if on else 1, cv2.LINE_AA)
        mid = np.array(e["path_cm"][len(e["path_cm"]) // 2]); tagp = e["edge_id"].split("-")[-1]
        for p in cap:
            d = np.array(p["dir"]); p0 = np.array(pj(mid)); q = p0 + np.array([d @ u, -(d @ v)]) * 34; cv2.arrowedLine(img, tuple(p0), tuple(q.astype(int)), (15, 15, 15), 2, cv2.LINE_AA, tipLength=0.35)
            lines.append((FCOL[faces[p["hook_face"]]["facing"]], "%s: %s · %s 감기(벽과 %d°, %s) · 깊이 %.0fcm · 높이 %.0fcm" % (tagp, p["dir_ko"], FKO[faces[p["hook_face"]]["facing"]], round(p["hook_wall_angle_deg"]), "걸림" if p["hook_kind"] == "incut" else "마찰", p["hook_depth_cm"], e["height_cm"])))
        if e["pinch_capable"]: lines.append(((40, 40, 40), "%s: 맞잡기 가능 (두 면 %d° 꺾임)" % (tagp, round(e["angle_deg"]))))
        if on: p0 = pj(mid); cv2.putText(img, tagp, (p0[0] + 5, p0[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA); cv2.putText(img, tagp, (p0[0] + 5, p0[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)
    t = Image.new("RGB", (TW, TH), "white"); t.paste(Image.fromarray(img[:400, :TW]), (0, 30)); dr = ImageDraw.Draw(t)
    dr.text((4, 3), "%s %s · 모서리 %d개" % (h["hold_id"], h.get("source_id") or "", len(edges)), font=font(18), fill=(0, 0, 0))
    for k, (col, tx) in enumerate(lines[:10]): y = 436 + 19 * k; dr.rectangle([4, y + 3, 16, y + 15], fill=col, outline=(90, 90, 90)); dr.text((22, y), tx, font=font(12), fill=(30, 30, 30))
    if not lines: dr.text((4, 436), "잡을 수 있는 모서리 없음", font=font(13), fill=(120, 120, 120))
    tiles.append(np.asarray(t))
while len(tiles) % 5: tiles.append(np.full_like(tiles[0], 255))
body = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]); head = Image.new("RGB", (body.shape[1], 64), "white"); dr = ImageDraw.Draw(head); x = 10
dr.text((10, 4), "추가분 1: 모서리 — 굵은 검정 선 = 잡을 수 있는 모서리 (감아 당기기 또는 맞잡기), 화살표 = 감아 당기는 방향, 가는 회색 선 = 못 잡는 모서리", font=font(17), fill=(0, 0, 0))
for nm_, ko, c in FACE: dr.rectangle([x, 36, x + 18, 54], fill=c, outline=(90, 90, 90)); dr.text((x + 24, 35), ko, font=font(14), fill=(30, 30, 30)); x += 46 + int(dr.textlength(ko, font=font(14)))
dr.text((x + 20, 35), "색 = 나눈 면이 보는 쪽 (전달분 그림과 같은 기준, 뒷면 = 벽 쪽을 보는 면)", font=font(13), fill=(90, 90, 90))
Image.fromarray(np.vstack([np.asarray(head), body])).save(OUT + "check_edges.jpg", quality=90)
ne = sum(len(r["edges"]) for r in res.values()); npull = sum(p["pull_capable"] for r in res.values() for e in r["edges"] for p in e["pulls"]); npin = sum(e["pinch_capable"] for r in res.values() for e in r["edges"])
ngrab = sum(e["pinch_capable"] or any(p["pull_capable"] for p in e["pulls"]) for r in res.values() for e in r["edges"])
print("홀드 %d개 · 모서리 %d개 · 잡을 수 있는 모서리 %d개 (감아 당기는 방향 %d개, 맞잡기 %d개) · 기준: 면과 벽 %.0f°, 면끼리 %.0f° → %s" % (len(res), ne, ngrab, npull, npin, PULL_WALL_ANGLE, PINCH_FOLD_ANGLE, OUT))
