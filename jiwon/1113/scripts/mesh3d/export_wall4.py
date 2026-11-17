"""4번 벽(내가 만드는 벽: 받은 3D·새로 만든 모양을 골라 놓은 것)을 시뮬 전달 형식(시뮬전달_데이터명세.md, final/ 과 같은 구조)으로 내보낸다.
(11/12 사용자: '어느 정도 정리 완료했고 이제 빨강 홀드에 대한 문제로 만들고 싶어. 이후에 시뮬레이션 돌릴 거임')
 - 벽: 깨끗한 벽(composite/wall_clean.npz). 홀드: 4번 벽에 넣은 것 전부, 손 조정(이동·회전·크기)을 적용한 자리. 벽 속에 묻힌 부분은 잘라 내고 벽 위로 보이는 부분만 (사용자가 높이를 맞추려고 밀어 넣은 홀드가 있음).
 - 홀드 번호: 우리 번호가 있으면 그대로(H018…), 새 자리 8000+번호는 H###, 번호 없는 받은 조각은 L05 / R21-3 처럼. ALIAS 에 적힌 조각은 우리 홀드로 봄 (오른쪽 벽 조각 26 = R4 H132: 사용자가 빨강으로 칠해 R4 로 씀).
 - 문제: 지금은 빨강(1102-01-P2)만. target = 우리 3D 에서 빨강 문제에 든 홀드 가운데 4번 벽에 있는 것.
만드는 것: out/mesh3d/bkred_1102/final_wall4/ (wall_cm_full.ply, face_hold_label.npy, parts/, sim_export/, check_roles.png)
사용: python export_wall4.py"""
import os, sys
if os.environ.get("WALL4_ALLOW_OVERWRITE") != "1": sys.exit("이 스크립트는 주하에게 이미 준 폴더(final_wall4/)를 덮어씁니다. 11/13 부터는 final_wall4_v3/ 를 씁니다 (export_wall4_v3.py). 정말 다시 만들려면 WALL4_ALLOW_OVERWRITE=1 을 주고 돌리세요.")
import json, os, re, shutil, numpy as np, cv2, open3d as o3d
from scipy.spatial import cKDTree
from wall_state import effective, Wall, O_
B = "out/mesh3d/bkred_1102/"; OUT = B + "final_wall4/"; SRC = B + "final/sim_export/"; PID = "1102-01-P2"; ALIAS = {5126: (132, "오른쪽 벽 조각 26 을 R4 로 씀")}
PALN = dict(red=[200, 52, 48], black=[66, 66, 70], gray=[128, 128, 132], yellow=[236, 196, 60], orange=[236, 140, 50], green=[98, 150, 80], blue=[62, 104, 188], mint=[120, 200, 190], pink=[236, 140, 170], white=[232, 232, 226], purple=[140, 90, 190])
P = effective(); Wl = Wall(); H = Wl.H; J = json.load(open(B + "final/viewer3d.json", encoding="utf-8")); HM = {h["k"]: h for h in J["holds"]}; OLD = {h["hold_id"]: h for h in json.load(open(SRC + "holds_wall_cm.json", encoding="utf-8"))["holds"]}; OLDP = json.load(open(SRC + f"problems/{PID}.json", encoding="utf-8"))
assert not P["pending"], f"화면이 아직 적용하지 않은 맞춤이 있음: {P['pending']} — 벽 만들기 화면을 한 번 새로고침한 뒤에 내보낼 것"
WZ = np.load(O_ + "wall_clean.npz"); WV, WF = WZ["V"].astype(float), WZ["F"].astype(int); ktw = cKDTree(WV[:, :2])
if os.path.isdir(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "parts"); os.makedirs(OUT + "sim_export/problems")
def cname(rgb): return min(PALN, key=lambda n: sum((a - b) ** 2 for a, b in zip(PALN[n], rgb)))
def ply(path, V, F, rgb):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F)); m.vertex_colors = o3d.utility.Vector3dVector(np.tile(np.array(rgb) / 255.0, (len(V), 1))); m.compute_vertex_normals(); o3d.io.write_triangle_mesh(path, m, write_ascii=False)
holds = []; allV = [WV]; allF = [WF]; lab = [np.zeros(len(WF), np.int32)]; off = len(WV); ply(OUT + "parts/wall.ply", WV, WF, [150, 150, 150]); used_ids = set()
for ks, key in sorted(P["picks"].items(), key=lambda kv: int(kv[0])):
    k = int(ks)
    if k not in H or key not in H[k]["cands"]: continue
    h = H[k]; X, f = Wl.placed(k, key, P["xforms"].get(ks)); above = X[:, 2] - WV[ktw.query(X[:, :2])[1], 2]; f = f[(above[f] > -0.5).any(1)]      # 벽 속에 완전히 묻힌 면은 뺌
    if len(f) < 20: print("  건너뜀(벽 위로 보이는 면이 거의 없음):", h["id"]); continue
    u = np.unique(f); mp = -np.ones(len(X), int); mp[u] = np.arange(len(u)); X = X[u]; f = mp[f]; ko = ALIAS[k][0] if k in ALIAS else (k - 8000 if 8000 <= k < 9000 else k); hm = HM.get(ko)
    if hm: hid = hm["hold_id"]
    else: m_ = re.match(r"(왼쪽|오른쪽) 벽 조각 (\d+)(?: \((\d+)\))?", h["id"]); hid = ("L" if m_.group(1) == "왼쪽" else "R") + f"{int(m_.group(2)):02d}" + (f"-{m_.group(3)}" if m_.group(3) else "")
    assert hid not in used_ids, hid; used_ids.add(hid); rgb = P["colors"].get(ks) or h["rgb"]; color = (hm["color"] if hm and ks not in P["colors"] and k not in ALIAS else cname(rgb)); pids = list(hm.get("problem_ids") or []) if hm else []
    c = X.mean(0); r = float(np.linalg.norm(X[:, :2] - c[:2], axis=1).max()); wi = ktw.query_ball_point(c[:2], r + 6.0); wp = WV[wi]; wc = wp.mean(0); n = np.linalg.svd(wp - wc)[2][2]; n = n if n[2] > 0 else -n; e1 = np.array([1.0, 0, 0]) - n[0] * n; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    tri = X[f]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if (fn @ n).sum() < 0: f = f[:, ::-1]                          # 면이 벽 밖을 보게
    a, b_, hh = (X - wc) @ e1, (X - wc) @ e2, (X - wc) @ n; ply(OUT + f"parts/{hid}.ply", X, f, rgb); old = OLD.get(hid, {})
    holds.append(dict(hold_id=hid, problem_ids=pids, source_id=(hm.get("source_id") if hm else None), color=color, is_volume=bool(hm.get("is_volume")) if hm else bool(r > 30), file=f"parts/{hid}.ply", center_cm=np.round(c, 2).tolist(), bbox_min_cm=np.round(X.min(0), 2).tolist(), bbox_max_cm=np.round(X.max(0), 2).tolist(), width_cm=round(float(a.max() - a.min()), 1), height_cm=round(float(b_.max() - b_.min()), 1), protrusion_cm=round(float(hh.max()), 1), wall_normal=np.round(n, 3).tolist(), n_tris=int(len(f)),
                      hold_type=old.get("hold_type"), wall_point_cm=np.round(c - ((c - wc) @ n) * n, 2).tolist(), outline_cm=None, mesh_detail={"O": "relief", "M": "modeled"}.get(key, "received3d"), shape_source={"O": "우리 3D", "L": "받은 3D 왼쪽 벽", "R": "받은 3D 오른쪽 벽", "M": "사진 보고 새로 만든 모양"}[key], note=(ALIAS[k][1] if k in ALIAS else None), grips=[], grip_dirs=[], _k=ko, _rgb=rgb))
    allV.append(X); allF.append(f + off); lab.append(np.full(len(f), ko, np.int32)); off += len(X)
holds.sort(key=lambda h: (-round(h["center_cm"][1] / 15), h["center_cm"][0])); V = np.concatenate(allV); F = np.concatenate(allF); L = np.concatenate(lab); np.save(OUT + "face_hold_label.npy", L)
colv = np.tile(np.array([150, 150, 150.0]), (len(V), 1)); o_ = len(WV)
for X, hd in zip(allV[1:], [next(h for h in holds if h["_k"] == int(l[0])) for l in lab[1:]]): colv[o_:o_ + len(X)] = hd["_rgb"]; o_ += len(X)
m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F)); m.vertex_colors = o3d.utility.Vector3dVector(colv / 255.0); m.compute_vertex_normals(); o3d.io.write_triangle_mesh(OUT + "wall_cm_full.ply", m, write_ascii=False)
# ---- 문제·벽 정보
tgt = [h["hold_id"] for h in holds if PID in h["problem_ids"]]; miss = [x for x in OLDP["problem"]["target_hold_ids"] if x not in tgt]; prob = dict(OLDP["problem"], target_hold_ids=sorted(tgt), start_hold_ids=[x for x in OLDP["problem"]["start_hold_ids"] if x in tgt], top_hold_ids=[x for x in OLDP["problem"]["top_hold_ids"] if x in tgt])
prob["note"] = OLDP["problem"].get("note", "") + " | 4번 벽(받은 3D 홀드 모양을 골라 놓은 벽)에서 내보냄. R4(H132)는 오른쪽 벽 받은 3D 조각 26 의 모양"
wall = dict(OLDP["wall"], n_holds=len(holds), problem_ids=[PID], n_tris_wall=int(len(WF)), n_tris_holds=int(len(F) - len(WF)), mesh_note="벽은 평평한 판 5장으로 정리한 깨끗한 벽 메시. 홀드는 조각마다 따로 된 메시(받은 3D(Tripo) 모양·우리 3D 모양·사진 보고 새로 만든 모양 가운데 사람이 고른 것)를 벽 위에 놓은 것이고, 벽 속에 묻힌 부분은 잘라 냄. 홀드와 벽은 이어져 있지 않음(겹쳐 있음). face_hold_label.npy 로 wall_cm_full.ply 의 면마다 홀드 번호(0=벽, 우리 번호가 없는 받은 조각은 5000 이상)를 알 수 있음", source="4번 벽 (tripo/pairs.json 의 picks·xforms, " + str(P.get("saved_at")) + " 저장분)")
for h in holds: h.pop("_k"); h.pop("_rgb")
json.dump(dict(wall=wall, holds=holds), open(OUT + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(dict(problem=prob, wall=wall, holds=[dict(h, role="target" if PID in h["problem_ids"] else "notTarget") for h in holds]), open(OUT + f"sim_export/problems/{PID}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); json.dump(dict(problems=[prob]), open(OUT + "sim_export/problems.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# ---- 확인 그림: 정면에서 본 벽. 빨강 = target, 그 밖의 홀드는 제 색을 옅게, 벽은 회색
SC = 3.0; lo = V[:, :2].min(0) - 5; W_, H_ = [int(x) for x in np.ceil((V[:, :2].max(0) + 5 - lo) * SC)]; im = np.full((H_, W_, 3), 228, np.uint8); px = lambda Z: np.stack([(Z[:, 0] - lo[0]) * SC, H_ - 1 - (Z[:, 1] - lo[1]) * SC], 1).astype(np.int32); g = -np.array(wall["gravity_unit_in_wall_frame"])
for h in sorted(holds, key=lambda h: h["center_cm"][2]):
    mm = o3d.io.read_triangle_mesh(OUT + h["file"]); X = np.asarray(mm.vertices); f = np.asarray(mm.triangles); mk = np.zeros((H_, W_), np.uint8); cv2.fillPoly(mk, [t for t in px(X)[f]], 1); t_ = PID in h["problem_ids"]; col = np.array([48, 52, 215]) if t_ else (0.5 * np.array(PALN[h["color"]])[::-1] + 0.5 * 228); im[mk > 0] = col; cn, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cn, -1, (0, 0, 120) if t_ else (150, 150, 150), 2 if t_ else 1)
for h in holds:
    if PID in h["problem_ids"]: c = px(np.array([h["center_cm"]]))[0]; t = (h["source_id"] or h["hold_id"]) + (" start" if h["hold_id"] in prob["start_hold_ids"] else " top" if h["hold_id"] in prob["top_hold_ids"] else ""); cv2.putText(im, t, (int(c[0]) - 16, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4); cv2.putText(im, t, (int(c[0]) - 16, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
cv2.imwrite(OUT + "check_roles.png", im); fp = wall.get("floor_plane"); hgt = lambda c: float(np.array(fp["normal"]) @ np.array(c) - fp["offset_cm"]) if fp else float("nan")
print(f"내보냄: {OUT}  홀드 {len(holds)}개 (벽 {len(WF)} 삼각형, 홀드 {len(F) - len(WF)} 삼각형)"); print(f"빨강 문제 {PID}: target {len(tgt)}개 {sorted(tgt)} | 시작 {prob['start_hold_ids']} 탑 {prob['top_hold_ids']} | 예전 문제에 있었는데 4번 벽에 없는 것: {miss or '없음'}")
for h in holds:
    if PID in h["problem_ids"]: print(f"  {h['hold_id']} {h['source_id'] or '':3s} {h['shape_source']:14s} 가로 {h['width_cm']:5.1f} 세로 {h['height_cm']:5.1f} 벽에서 {h['protrusion_cm']:4.1f}cm 나옴 · 바닥에서 {hgt(h['center_cm']):4.0f}cm · 삼각형 {h['n_tris']}")
import subprocess, sys; subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "apply_grips4.py")])      # 그어 둔 입구(계수)가 있으면 다시 넣음. 홀드를 옮긴 뒤라면 입구 자리가 안 맞을 수 있음 → grips4_export.py 를 다시 돌리고 화면에서 확인
