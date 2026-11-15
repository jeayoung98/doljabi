"""4번 벽(11/13 완성본, 문제 4개)을 시뮬 전달 형식으로 내보낸다 → out/mesh3d/bkred_1102/final_wall4_v3/
  ★ 주하에게 이미 준 final_wall4/, final_wall4_v2/ 와 그 zip 은 건드리지 않는다. 이 스크립트는 final_wall4_v3/ 에만 쓴다.
  예전 export_wall4.py 와 다른 점:
   - 문제: tripo/pairs.json 의 problems4 (검정 A · 빨강 · 검정 B · 파랑, 시작·탑 포함)를 그대로 씀. members 가운데 4번 벽에 없는(picks 에 없는) 옛 자리는 뺌.
     단 ALIAS 에 적힌 조각은 우리 홀드 번호의 소속을 물려받음 (오른쪽 벽 조각 26 = R4 H132: members 에 132 로 적혀 있음).
   - 홀드는 처음부터 벽 표면에서 잘라 '벽 위로 올라온 부분'만 (wallclip.py. 11/12 사용자: 벽 뒤에 밀어 넣어 높이를 맞춘 것이라 벽 위로 올라온 것만 기준).
   - 볼륨이나 다른 홀드 위에 얹힌 홀드는 그 밑의 것 속으로 들어간 부분도 자름 → 겉으로 보이는 면만 (11/13 사용자). 홀드에 cut_inside_other_ratio, hidden_by 를 적음.
   - 자리 8950 (벽 연장 판)은 홀드가 아니라 벽에 붙임.
   - 새 자리 이름: 80xx = 그 우리 홀드를 새로 만든 것(H083…), 83xx·84xx·85xx = 'G3-21' 처럼 받은 묶음 이름, 89xx = N01…, 5000·7000번대 = L05 / R20-2 처럼.
   - face_label 을 바로 넣음 (face_hold_label.npy 의 번호).
  다음 순서: grips4_export.py (입구 긋는 화면 자료) → 사람이 입구 긋기 → apply_grips4.py → push_faces.py --final <v3> --problem any → apply_friction4.py
사용: python scripts/mesh3d/export_wall4_v3.py"""
import json, os, re, shutil, sys, time
import numpy as np, cv2, open3d as o3d, trimesh
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wall_state import effective, Wall, O_
from wallclip import WallSurface, clip_above

B = "out/mesh3d/bkred_1102/"; OUT = B + "final_wall4_v3/"; SRC = B + "final/sim_export/"; ALIAS = {5126: (132, "오른쪽 벽 조각 26 을 R4 로 씀")}; NOT_HOLD = {8950: "벽 연장 판"}
# 11/13 사용자 "찐최종": 빨강 문제 홀드의 이름(source_id)은 사용자가 그림으로 준 번호를 쓴다 (예전 이름 R1~R9 는 안 씀). hold_id 는 그대로. K2 는 번호가 없어 그대로
RED_NAMES = {"H018": "3", "H041": "2", "H050": "109", "H051": "112", "H059": "113", "H070": "106", "H084": "110", "H097": "116", "H130": "99", "H132": "160", "H032": None}      # H032 (가운데 위 큰 검정 삼각 볼륨): 11/13 사용자 "H032임" → 프로그램이 붙였던 이름 K2 를 떼고 hold_id 로 부름 (source_id = null)
RED_OLD = {"H018": "R5", "H041": "R6", "H050": "R1", "H051": None, "H059": "R3", "H070": "R7", "H084": "R8", "H097": "R2", "H130": "R9", "H132": "R4"}      # 2판까지 쓰던 이름 (문서의 대조표용)
assert "final_wall4_v3" in OUT
PALN = dict(red=[200, 52, 48], black=[66, 66, 70], gray=[128, 128, 132], yellow=[236, 196, 60], orange=[236, 140, 50], green=[98, 150, 80], blue=[62, 104, 188], mint=[120, 200, 190], pink=[236, 140, 170], white=[232, 232, 226], purple=[140, 90, 190])
SHAPE = {"O": ("relief", "우리 3D"), "M": ("modeled", "사진·점 구름 보고 새로 만든 모양"), "L": ("received3d", "받은 3D 왼쪽 벽"), "R": ("received3d", "받은 3D 오른쪽 벽"), "G": ("received3d", "받은 3D (GLB3)"), "G2": ("received3d", "받은 3D (GLB2)"), "G4": ("received3d", "받은 3D (GLB4)")}
P = effective(); Wl = Wall(); H = Wl.H; assert not P["pending"], f"화면이 아직 적용하지 않은 맞춤이 있음: {P['pending']}"
HM = {h["k"]: h for h in json.load(open(B + "final/viewer3d.json", encoding="utf-8"))["holds"]}; OLD = {h["hold_id"]: h for h in json.load(open(SRC + "holds_wall_cm.json", encoding="utf-8"))["holds"]}
OLDW = json.load(open(SRC + "problems/1102-01-P2.json", encoding="utf-8"))["wall"]; OLDPR = {p["problem_id"]: p for p in json.load(open(SRC + "problems.json", encoding="utf-8"))["problems"]}; P4 = P["problems4"]
cname = lambda rgb: min(PALN, key=lambda n: sum((a - b) ** 2 for a, b in zip(PALN[n], rgb)))
def ply(path, V, F, rgb):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F)); m.vertex_colors = o3d.utility.Vector3dVector(np.tile(np.array(rgb) / 255.0, (len(V), 1))); m.compute_vertex_normals(); o3d.io.write_triangle_mesh(path, m, write_ascii=False)
def name_of(k, h):      # → (hold_id, 번호(face_label), 우리 홀드 정보 또는 None)
    if k in ALIAS: return HM[ALIAS[k][0]]["hold_id"], ALIAS[k][0], HM[ALIAS[k][0]]
    if k in HM: return HM[k]["hold_id"], k, HM[k]
    if 8000 <= k < 8300 and k - 8000 in HM: return HM[k - 8000]["hold_id"], k - 8000, HM[k - 8000]      # 그 우리 홀드를 새로 만든 것
    m = re.match(r"새 홀드 (G\d)-(\d+)", h["id"])
    if m: return f"{m.group(1)}-{int(m.group(2)):02d}", k, None
    m = re.match(r"(왼쪽|오른쪽) 벽 조각 (\d+)(?: \((\d+)\))?", h["id"])
    if m: return ("L" if m.group(1) == "왼쪽" else "R") + f"{int(m.group(2)):02d}" + (f"-{m.group(3)}" if m.group(3) else ""), k, None
    assert 8900 <= k < 8950, (k, h["id"]); return "N%02d" % (k - 8900), k, None

if os.path.isdir(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "parts"); os.makedirs(OUT + "sim_export/problems")
# ---- 벽: 깨끗한 벽 + 벽 연장 판
WZ = np.load(O_ + "wall_clean.npz"); WV, WF = WZ["V"].astype(float), WZ["F"].astype(int); nclean = len(WF)
for k in NOT_HOLD:
    if str(k) in P["picks"]: X, f = Wl.placed(k, P["picks"][str(k)], P["xforms"].get(str(k))); WF = np.concatenate([WF, f + len(WV)]); WV = np.concatenate([WV, X])
ply(OUT + "parts/wall.ply", WV, WF, [150, 150, 150]); WS = WallSurface(OUT + "parts/wall.ply"); ktw = cKDTree(WV[:, :2]); area = lambda V, F: float(trimesh.Trimesh(V, F, process=False).area)
# ---- 홀드 1) 놓고 벽 표면에서 자름
holds, parts, used, skipped, items = [], [], {}, [], []
for ks, key in sorted(P["picks"].items(), key=lambda kv: int(kv[0])):
    k = int(ks)
    if k in NOT_HOLD or k not in H or key not in H[k]["cands"]: continue
    h = H[k]; X0, f0 = Wl.placed(k, key, P["xforms"].get(ks)); X, f = X0, f0
    for _ in range(2): X, f = clip_above(X, f, WS.sd(X))
    if len(f) < 20: skipped.append(h["id"]); continue
    hid, lab, hm = name_of(k, h); assert hid not in used, (hid, k, used[hid]); used[hid] = k
    c = X.mean(0); r = float(np.linalg.norm(X[:, :2] - c[:2], axis=1).max()); wp = WV[ktw.query_ball_point(c[:2], r + 6.0)]; wc = wp.mean(0); n = np.linalg.svd(wp - wc)[2][2]; n = n if n[2] > 0 else -n
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.core.Tensor(X0.astype(np.float32)), o3d.core.Tensor(f0.astype(np.uint32)))      # 가리는 쪽으로 쓸 때는 자르기 전 온전한 모양
    items.append(dict(k=k, ks=ks, key=key, h=h, hid=hid, lab=lab, hm=hm, X0=X0, f0=f0, X=X, f=f, n=n, wc=wc, sc=sc, lo=X0.min(0), hi=X0.max(0), a0=area(X0, f0), a_wall=area(X, f), hidden_by=[]))
# ---- 홀드 2) 다른 홀드·볼륨 속으로 들어간 부분을 자름 → 겉으로 보이는 면만 남음
#   (11/13 사용자: '볼륨 위에 얹히거나 홀드 위의 홀드는 전부 올라간 걸 기준으로 잘라. 볼륨 기준으로 눈에 보이는 부분 메시만. 홀드 안쪽까지 추적 안 되게, 결국 바깥으로 보이는 부분에 대해서만')
#   어떤 점이 다른 홀드 B 의 속인지: 그 점에서 벽 밖 쪽으로 쏜 광선이 B 의 겉면을 홀수 번 지나면 속 (B 가 닫힌 덩어리든, 벽 쪽이 뚫린 껍데기든 맞음). 조금 기울인 광선 3개의 다수결.
#   밑에 깔린 쪽(볼륨)에서도 위에 얹힌 홀드가 덮은 자리는 같은 규칙으로 빠진다 → 서로 겹친 홀드들은 바깥 껍데기만 남는다.
def signed_to(Pts, n, Bi):      # + = B 밖(겉면까지 거리), - = B 속
    e1 = np.cross(n, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); votes = np.zeros(len(Pts), int)
    for d in (n, n + 0.12 * e1 + 0.05 * e2, n - 0.07 * e1 - 0.11 * e2):
        d = d / np.linalg.norm(d); rays = o3d.core.Tensor(np.concatenate([Pts, np.tile(d, (len(Pts), 1))], 1).astype(np.float32)); votes += (Bi["sc"].count_intersections(rays).numpy() % 2 == 1)
    dist = Bi["sc"].compute_distance(o3d.core.Tensor(Pts.astype(np.float32))).numpy().astype(float); return np.where(votes >= 2, -dist, dist)
def hidden_s(it, X):      # 꼭짓점마다: 다른 홀드들까지의 부호 거리 가운데 가장 작은 것, 그리고 속에 넣은 홀드별 꼭짓점 수
    s = np.full(len(X), 1e3); who = {}
    for B_ in items:
        if B_ is it or (it["X"].min(0) > B_["hi"] + 0.5).any() or (it["X"].max(0) < B_["lo"] - 0.5).any(): continue
        near = ((X > B_["lo"] - 0.5) & (X < B_["hi"] + 0.5)).all(1)
        if not near.any(): continue
        sb = signed_to(X[near], it["n"], B_); s[near] = np.minimum(s[near], sb)
        if (sb < -0.3).sum() >= 5: who[B_["hid"]] = int((sb < -0.3).sum())
    return s, who
for it in items:      # 판단은 모두 '벽에서만 자른 모양'(it["X"]) 기준으로 하고, 결과는 따로 담아 둠 (자른 순서가 결과에 영향을 주지 않게)
    X, f = it["X"], it["f"]
    for rnd in range(2):
        s, who = hidden_s(it, X)
        if rnd == 0:
            it["hidden_by"] = sorted(who, key=lambda q: -who[q])
            if not who and not (s < 0).any(): break
            if np.linalg.norm(X[f[:, [1, 2, 0]]] - X[f], axis=2).max() > 2.0:      # 긴 삼각형(구멍 메운 부채꼴 등)은 꼭짓점만 봐서는 가운데가 덮였는지 모름 → 변 2cm 아래로 잘게 나눈 뒤 판단
                X, f = trimesh.remesh.subdivide_to_size(X, f, 2.0); X, f = np.asarray(X, float), np.asarray(f, int); s, who = hidden_s(it, X)
        if not (s < 0).any(): break
        X, f = clip_above(X, f, s)
    it["Xv"], it["fv"] = X, f
for it in items:
    X, f = it["Xv"], it["fv"]; h, hid, lab, hm, k, ks, key, n, wc = (it[q] for q in ("h", "hid", "lab", "hm", "k", "ks", "key", "n", "wc"))
    if len(f) < 20: skipped.append(h["id"] + " (다른 홀드에 다 가려짐)"); continue
    tri = X[f]; A_ = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2; sres, _ = hidden_s(it, tri.mean(1)); it["left_in"] = float(A_[sres < -0.3].sum() / A_.sum())
    rgb = P["colors"].get(ks) or h["rgb"]; color = cname(rgb)      # 벽 만들기 화면에 보이는 색 그대로
    mem = P4["members"].get(ks) or (P4["members"].get(str(lab)) if str(lab) != ks and str(lab) not in P["picks"] else None) or []      # ALIAS·새로 만든 것은 우리 번호의 소속을 물려받음
    c = X.mean(0); e1 = np.array([1.0, 0, 0]) - n[0] * n; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if (fn @ n).sum() < 0: f = f[:, ::-1]
    a, b_, hh = (X - wc) @ e1, (X - wc) @ e2, (X - wc) @ n; ply(OUT + f"parts/{hid}.ply", X, f, rgb); old = OLD.get(hid, {}); det, src = SHAPE[key]; a_vis = area(X, f)
    holds.append(dict(hold_id=hid, problem_ids=sorted(mem), source_id=RED_NAMES.get(hid, hm.get("source_id") if hm else None), color=color, is_volume=bool(hm.get("is_volume")) if hm else bool(np.ptp(X[:, :2], axis=0).max() > 60), file=f"parts/{hid}.ply", face_label=int(lab), center_cm=np.round(c, 2).tolist(), bbox_min_cm=np.round(X.min(0), 2).tolist(), bbox_max_cm=np.round(X.max(0), 2).tolist(),
                      width_cm=round(float(a.max() - a.min()), 1), height_cm=round(float(b_.max() - b_.min()), 1), protrusion_cm=round(float(hh.max()), 1), wall_normal=np.round(n, 3).tolist(), n_tris=int(len(f)), cut_below_wall_ratio=round(1 - it["a_wall"] / it["a0"], 3), cut_inside_other_ratio=round(1 - a_vis / it["a_wall"], 3), hidden_by=it["hidden_by"],
                      hold_type=old.get("hold_type"), wall_point_cm=np.round(c - ((c - wc) @ n) * n, 2).tolist(), outline_cm=None, mesh_detail=det, shape_source=src, place_name=h["id"], note=(ALIAS[k][1] if k in ALIAS else None), grips=[], grip_dirs=[]))
    parts.append((hid, X, f, rgb, int(lab), k))
by_k = {k: hid for hid, _, _, _, _, k in parts}; by_lab = {lab: hid for hid, _, _, _, lab, _ in parts}; hid_of = lambda k: by_k.get(k) or by_lab.get(k)
holds.sort(key=lambda h: (-round(h["center_cm"][1] / 15), h["center_cm"][0]))
V = np.concatenate([WV] + [p[1] for p in parts]); off = np.cumsum([len(WV)] + [len(p[1]) for p in parts]); F = np.concatenate([WF] + [p[2] + o for p, o in zip(parts, off)]); L = np.concatenate([np.zeros(len(WF), np.int32)] + [np.full(len(p[2]), p[4], np.int32) for p in parts]); np.save(OUT + "face_hold_label.npy", L)
colv = np.concatenate([np.tile([150.0, 150, 150], (len(WV), 1))] + [np.tile(np.array(p[3], float), (len(p[1]), 1)) for p in parts])
m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F)); m.vertex_colors = o3d.utility.Vector3dVector(colv / 255.0); m.compute_vertex_normals(); o3d.io.write_triangle_mesh(OUT + "wall_cm_full.ply", m, write_ascii=False)
# ---- 문제
probs, dropped = [], {}
for d in P4["defs"]:
    pid = d["id"]; tgt = sorted(h["hold_id"] for h in holds if pid in h["problem_ids"]); st = [hid_of(k) for k in P4["start"].get(pid, [])]; tp = [hid_of(k) for k in P4["top"].get(pid, [])]; assert all(st) and all(tp) and set(st) <= set(tgt) and set(tp) <= set(tgt), (pid, st, tp)
    dropped[pid] = sorted(int(ks) for ks, ids in P4["members"].items() if pid in ids and hid_of(int(ks)) is None); o = OLDPR.get(pid, {})
    probs.append(dict(problem_id=pid, name=d["name"], gym=OLDW["gym"], wall_id=OLDW["wall_id"], colors=o.get("colors") or [cname([int(d["color"][i:i + 2], 16) for i in (1, 3, 5)])], display_color=d["color"], grade=o.get("grade"), target_hold_ids=tgt, start_hold_ids=st, top_hold_ids=tp,
                      note="문제 홀드·시작·탑 = 사람이 4번 벽 화면(문제 묶기)에서 고른 것 (%s 저장분)" % P.get("saved_at")))
wall = dict({k: v for k, v in OLDW.items() if k not in ("panels", "friction", "contact_model", "surface")}, n_holds=len(holds), problem_ids=[p["problem_id"] for p in probs], n_tris_wall=int(len(WF)), n_tris_holds=int(len(F) - len(WF)), data_version=3,
            mesh_note="벽은 평평한 판 5장으로 정리한 깨끗한 벽 메시에, 오른쪽 끝을 x 350cm 까지 늘린 판(삼각형 %d개)을 붙인 것. 홀드는 조각마다 따로 된 메시(받은 3D 모양·우리 3D 모양·사진과 점 구름을 보고 새로 만든 모양 가운데 사람이 고른 것)를 벽 위에 놓고, 벽 표면에서 잘라 벽 위로 올라온 부분만 남김. 다른 홀드나 볼륨 위에 얹힌 홀드는 그 밑의 것 속으로 들어간 부분도 잘라 냈고, 밑에 깔린 쪽도 위의 홀드가 덮은 자리는 빠져 있음 (서로 겹친 홀드들은 겉으로 보이는 면만 남음). 홀드와 벽, 홀드와 홀드는 이어져 있지 않음. face_hold_label.npy 로 wall_cm_full.ply 의 면마다 홀드 번호(0=벽, 홀드의 face_label)를 알 수 있음" % (len(WF) - nclean),
            source="4번 벽 (tripo/pairs.json 의 picks·xforms·problems4, " + str(P.get("saved_at")) + " 저장분)", exported_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
json.dump(dict(wall=wall, holds=holds), open(OUT + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); json.dump(dict(problems=probs), open(OUT + "sim_export/problems.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for p in probs: json.dump(dict(problem=p, wall=wall, holds=[dict(h, role="target" if p["problem_id"] in h["problem_ids"] else "notTarget") for h in holds]), open(OUT + f"sim_export/problems/{p['problem_id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# ---- 확인 그림: 정면에서 본 벽. 문제 홀드 = 그 문제 색 테두리 + 이름, 그 밖의 홀드는 제 색을 옅게
SC = 3.0; lo = V[:, :2].min(0) - 5; W_, H_ = [int(x) for x in np.ceil((V[:, :2].max(0) + 5 - lo) * SC)]; im = np.full((H_, W_, 3), 228, np.uint8); px = lambda Z: np.stack([(Z[:, 0] - lo[0]) * SC, H_ - 1 - (Z[:, 1] - lo[1]) * SC], 1).astype(np.int32)
PC = {p["problem_id"]: tuple(int(p["display_color"][i:i + 2], 16) for i in (5, 3, 1)) for p in probs}; PN = {p["problem_id"]: p["problem_id"][-2:] for p in probs}; byid = {h["hold_id"]: h for h in holds}
for hid, X, f, rgb, lab, k in sorted(parts, key=lambda p: p[1][:, 2].mean()):
    h = byid[hid]; mk = np.zeros((H_, W_), np.uint8); cv2.fillPoly(mk, [t for t in px(X)[f]], 1); t_ = bool(h["problem_ids"]); im[mk > 0] = (np.array(rgb)[::-1] if t_ else 0.45 * np.array(rgb)[::-1] + 0.55 * 228)
    cn, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for i, pid in enumerate(h["problem_ids"][::-1]): cv2.drawContours(im, cn, -1, PC[pid] if PC[pid] != (0, 0, 0) else (40, 40, 40), 3 + 4 * i)
    if not t_: cv2.drawContours(im, cn, -1, (150, 150, 150), 1)
for h in holds:
    if h["problem_ids"]:
        c = px(np.array([h["center_cm"]]))[0]; st = [PN[p["problem_id"]] for p in probs if h["hold_id"] in p["start_hold_ids"]]; tp = [PN[p["problem_id"]] for p in probs if h["hold_id"] in p["top_hold_ids"]]
        t = (h["source_id"] or h["hold_id"]) + " " + "/".join(PN[i] for i in h["problem_ids"]) + (" start" if st else "") + (" top" if tp else "")
        cv2.putText(im, t, (int(c[0]) - 30, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 4); cv2.putText(im, t, (int(c[0]) - 30, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.imencode(".png", im)[1].tofile(OUT + "check_roles.png")
print(f"내보냄: {OUT}  홀드 {len(holds)}개 (벽 {len(WF)} 삼각형 = 깨끗한 벽 {nclean} + 연장 판 {len(WF) - nclean}, 홀드 {len(F) - len(WF)} 삼각형)" + (f" · 벽 위로 보이는 면이 거의 없어 뺀 것: {skipped}" if skipped else ""))
cut = np.array([h["cut_below_wall_ratio"] for h in holds]); print("  벽 속이라 잘린 비율: 0~%d%%, 10%% 넘는 홀드 %d개" % (round(100 * cut.max()), int((cut >= 0.1).sum())))
ci = sorted(((h["cut_inside_other_ratio"], h["source_id"] or h["hold_id"], h["hidden_by"]) for h in holds if h["cut_inside_other_ratio"] >= 0.005), reverse=True)
print("  다른 홀드·볼륨 속이라 더 잘린 홀드 %d개 (벽 위 겉넓이 기준 비율, 가린 홀드): %s" % (len(ci), ", ".join("%s %d%% ← %s" % (nm_, round(100 * c_), "/".join(hb[:3])) for c_, nm_, hb in ci[:40])))
print("  자른 뒤에도 다른 홀드 속(0.3cm 넘게)에 남은 넓이가 큰 홀드: " + ", ".join("%s %.1f%% (삼각형 %d개, 변 가운데값 %.1fcm)" % (it["hid"], 100 * it.get("left_in", 0), len(it["fv"]), float(np.median(np.linalg.norm(it["Xv"][it["fv"][:, 0]] - it["Xv"][it["fv"][:, 1]], axis=1)))) for it in sorted(items, key=lambda q: -q.get("left_in", 0))[:8]))
for p in probs: print("  %s %-10s 홀드 %2d개 | 시작 %s 탑 %s | 4번 벽에 없어 뺀 옛 자리 %s" % (p["problem_id"], p["name"], len(p["target_hold_ids"]), p["start_hold_ids"], p["top_hold_ids"], dropped[p["problem_id"]] or "없음"))
multi = [(h["source_id"] or h["hold_id"], [PN[i] for i in h["problem_ids"]]) for h in holds if len(h["problem_ids"]) > 1]; print("  여러 문제에 든 홀드:", multi or "없음")
