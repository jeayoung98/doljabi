"""3D 문제 편집(problem_viewer3d.html)에서 고친 홀드 모양·직접 그린 홀드를 주하용 sim 파일에 반영.
벽·홀드 메시를 화면에서 보는 그 메시(예전 '벽 3D 돌출 보기' 메시, final/relief_mesh.npz)에서 그대로 잘라 낸다.

읽는 것
  final/relief_mesh.npz                 export_viewer3d.py 가 만든 메시 (V, F, C 색, P 돌출, L 기본 홀드 번호)
  bkred_1102/relief_labels_1102-01.u16  화면에서 고친 뒤의 꼭짓점별 홀드 번호 (없으면 기본 번호)
  bkred_1102/outlines3d_1102-01.json    그린 외곽선(ops) + 직접 그린 홀드의 문제 소속
  final/sim_export/holds_wall_cm.json   기존 홀드 정보 (문제 소속은 apply_problems.py 가 먼저 반영)
쓰는 것 (final/)
  wall_cm_full.ply, face_hold_label.npy, parts/wall.ply, parts/H###.ply, sim_export/holds_wall_cm.json, problems.json, problems/<id>.json,
  그리고 전달 zip. 삼각형의 홀드 번호 = 세 번째 꼭짓점의 번호 (화면과 같은 규칙)
사용: python apply_relief.py   (apply_problems.py 다음에)
"""
import json, os, sys, colorsys, zipfile, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bkred_problems import load_defs, problem_objects

B = "out/mesh3d/bkred_1102/"; D = B + "final/"; OUTL = B + "outlines_1102-01.json"
OPS3D = B + "outlines3d_1102-01.json"; LAB3D = B + "relief_labels_1102-01.u16"; ZIP = "out/mesh3d/1102-01_검정빨강벽_시뮬전달_우리3D.zip"
if not os.path.exists(D + "relief_mesh.npz"): print("relief_mesh.npz 없음 → export_viewer3d.py 를 먼저 실행"); sys.exit(1)
Z = np.load(D + "relief_mesh.npz"); V, F, C, P, L0 = Z["V"].astype(float), Z["F"], Z["C"], Z["P"], Z["L"]
S3 = json.load(open(OPS3D, encoding="utf-8")) if os.path.exists(OPS3D) else {"ops": [], "holds": []}
L = L0.copy(); src = "기본 번호"
VJ = json.load(open(D + "viewer3d.json", encoding="utf-8")); baked = int(VJ.get("ops_baked", 0))
# 홀드 번호 = 이 메시의 번호(이미 반영된 작업까지 들어 있음) + 반영 전 작업을 그린 모양 그대로 다시 적용 (화면과 같은 계산, replay_ops3d.py).
#   화면이 저장한 번호 파일은 믿지 않음: 화면이 예전 메시를 든 채 저장하면 '다시 만든 면'의 꼭짓점 번호가 어긋난다 (11/11 K2 를 다시 만든 뒤 H1003 이 벽 전체에 흩어짐)
todo = S3.get("ops", [])[baked:]
if todo and str(S3.get("build_id", "0")) != str(VJ.get("build_id", "0")):
    print("!! 화면에서 저장한 작업이 지금 메시 것이 아닙니다. 3D 화면을 새로고침한 뒤 (고친 것이 보이는지 확인하고) 다시 반영해 주세요."); sys.exit(1)
if todo:
    from replay_ops3d import replay
    L = replay(L0, todo, lambda i: V).astype(L0.dtype); src = f"반영 전 작업 {len(todo)}개를 다시 적용한 번호"
if os.path.exists(LAB3D):
    lb = np.fromfile(LAB3D, np.uint16)
    if len(lb) == len(V) and (lb != L).any(): print(f"  (화면이 저장한 번호와 꼭짓점 {int((lb != L).sum())}개가 다름 → 작업 기록을 다시 적용한 쪽을 씀)")
    if len(lb) == len(V): L.astype(np.uint16).tofile(LAB3D)
J = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8")); BASE = {int(h["hold_id"][1:]): h for h in J["holds"]}
# 한 번 빠졌던 홀드(벽으로 돌렸다가 되돌린 것 등)가 돌아올 때 이름·색·종류를 잃지 않게, 기존 홀드 정보를 따로 보관해 둠
#   (다시 만들기로 홀드 번호가 바뀌면 run_bkred_final.sh 가 이 파일을 지움)
KEEP = D + "sim_export/holds_meta_base.json"
if os.path.exists(KEEP):
    for h in json.load(open(KEEP, encoding="utf-8")):
        k = int(h["hold_id"][1:])
        if k not in BASE and k < 1000: BASE[k] = {**h, "problem_ids": []}
USERP = {int(h["k"]): h.get("problem_ids", []) for h in S3.get("holds", []) if h.get("user")}
defs = load_defs(OUTL); PL = problem_objects(defs); PIDS = {p["problem_id"] for p in PL}


def color_name(rgb):
    h, s, v = colorsys.rgb_to_hsv(*np.clip(rgb, 0, 1))
    if v < 0.28 or (s < 0.25 and v < 0.42): return "black"
    if s < 0.2: return "white" if v > 0.75 else "gray"
    for hi, nm in ((0.04, "red"), (0.11, "orange"), (0.2, "yellow"), (0.45, "green"), (0.52, "mint"), (0.72, "blue"), (0.82, "purple"), (0.93, "pink")):
        if h < hi: return nm
    return "red"


def write_ply(path, fs):
    u = np.unique(F[fs]); mp = -np.ones(len(V), int); mp[u] = np.arange(len(u))
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V[u]), o3d.utility.Vector3iVector(mp[F[fs]]))
    m.vertex_colors = o3d.utility.Vector3dVector(C[u] / 255.0); m.compute_vertex_normals(); o3d.io.write_triangle_mesh(path, m, write_ascii=False)


L.astype(np.uint16).tofile(D + "relief_vlabels.u16")     # 꼭짓점별 번호 그대로 보관 → 다음 내보내기가 이걸 그대로 씀 (가까운 면에서 다시 옮겨 받으면 경계가 흔들림)
fl = L[F[:, 2]].astype(int)                              # 면의 홀드 번호 (세 번째 꼭짓점)
wallv = np.unique(F[fl == 0]); kW = cKDTree(V[wallv])
os.makedirs(D + "parts", exist_ok=True)
for f in os.listdir(D + "parts"): os.remove(D + "parts/" + f)
write_ply(D + "parts/wall.ply", np.where(fl == 0)[0])
out, gone, new = [], [], []
for k in sorted(set(np.unique(fl).tolist()) - {0}):
    fs = np.where(fl == k)[0]; X = V[np.unique(F[fs])]; b = BASE.get(k)
    if len(fs) < 4: continue
    # 주변 벽면(홀드 바깥 1.5~8cm 벽 꼭짓점)으로 평면
    cand = kW.query_ball_point(X.mean(0), np.linalg.norm(np.ptp(X, 0)) / 2 + 9); R_ = V[wallv[cand]] if len(cand) else np.zeros((0, 3))
    if len(R_):
        dd = cKDTree(X).query(R_)[0]; R_ = R_[(dd > 1.5) & (dd < 8)]
    if len(R_) >= 30:
        m = R_.mean(0); n = np.linalg.svd(R_ - m)[2][2]; e = np.abs((R_ - m) @ n); R2 = R_[e <= np.percentile(e, 80)]
        m = R2.mean(0); n = np.linalg.svd(R2 - m)[2][2]
        if np.mean((X - m) @ n) < 0: n = -n
    elif b: m, n = np.array(b["wall_point_cm"], float), np.array(b["wall_normal"], float)
    else: m, n = X.mean(0), np.array([0, 0, 1.0])
    e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1) + 1e-9; e2 = np.cross(n, e1)
    hid = f"H{k:03d}"; write_ply(D + f"parts/{hid}.ply", fs)
    geo = dict(file=f"parts/{hid}.ply", center_cm=np.round(X.mean(0), 2).tolist(), bbox_min_cm=np.round(X.min(0), 2).tolist(),
               bbox_max_cm=np.round(X.max(0), 2).tolist(), width_cm=round(float(np.ptp(X @ e1)), 1), height_cm=round(float(np.ptp(X @ e2)), 1),
               protrusion_cm=round(float(np.percentile((X - m) @ n, 99.5)), 1), wall_normal=np.round(n, 3).tolist(), n_tris=int(len(fs)),
               wall_point_cm=np.round(m, 2).tolist(), mesh_detail="relief")
    if b: h = {**b, **geo}                               # 기존 홀드: 이름·색·종류·문제 소속은 그대로, 모양만 이 메시 것으로
    else:
        col = color_name(np.median(C[np.unique(F[fs])] / 255.0, 0))
        h = dict(hold_id=hid, problem_ids=[p for p in USERP.get(k, []) if p in PIDS], source_id=None, color=col,
                 is_volume=bool(max(geo["width_cm"], geo["height_cm"]) > 40), hold_type=None, outline_cm=None, outline_source="3d", **geo)
        new.append(hid)
    h["hold_id"] = hid; h["problem_ids"] = [p for p in h["problem_ids"] if p in PIDS]
    for kk in ("outline_cm_auto", "on_volume"): h.pop(kk, None)
    out.append(h)
have = {int(h["hold_id"][1:]) for h in out}; gone = [b["hold_id"] for k, b in BASE.items() if k not in have]

# ---- 입구(걸리는 턱): 3D 화면에서 그은 선 → 그 선에 가장 가까운 홀드에 붙임
#   grips     사람이 그은 것 그대로 (턱의 두 끝, 당기는 방향, 깊이 단계)
#   grip_dirs 시뮬이 쓰는 값: 그 방향으로 당길 때 버티는 정도 coef (깊이 단계별 임시값), 손이 들어가는 폭
DEPTH = {"hand": ("손 전체", 1.0), "finger": ("손가락 전체", 0.9), "two": ("두 마디", 0.75), "one": ("한 마디", 0.5), "half": ("한 마디 미만", 0.3)}      # 깊은 것부터. 손가락 전체는 11/12 사용자 요청으로 추가 (계수는 임시값)
for h in out: h["grips"] = []; h["grip_dirs"] = []
kV = cKDTree(V); byk = {int(h["hold_id"][1:]): h for h in out}; n_grip = 0
for g in S3.get("grips", []):
    a, b_ = np.array(g["a"], float), np.array(g["b"], float)
    ks = [int(L[kV.query(p)[1]]) for p in ((a + b_) / 2, a, b_)] + [int(g.get("k", 0))]
    k = next((x for x in ks if x in byk), None)
    if k is None: print("  !! 입구 하나가 어느 홀드에도 안 붙음 (그 자리 홀드가 없어짐):", g.get("hold_id"), g["a"]); continue
    d = np.array(g["dir"], float); d /= np.linalg.norm(d) + 1e-9; ko, coef = DEPTH.get(g.get("depth"), ("미정", None)); w = round(float(np.linalg.norm(b_ - a)), 1)
    byk[k]["grips"].append(dict(a_cm=np.round(a, 2).tolist(), b_cm=np.round(b_, 2).tolist(), dir=np.round(d, 3).tolist(), depth=g.get("depth"), depth_ko=ko, width_cm=w))
    byk[k]["grip_dirs"].append(dict(dir=np.round(d, 3).tolist(), coef=coef, kind="pull", depth=g.get("depth"), width_cm=w)); n_grip += 1

json.dump([b for k, b in sorted(BASE.items()) if k < 1000], open(KEEP, "w", encoding="utf-8"), ensure_ascii=False)
full = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
full.vertex_colors = o3d.utility.Vector3dVector(C / 255.0); full.compute_vertex_normals()
o3d.io.write_triangle_mesh(D + "wall_cm_full.ply", full, write_ascii=False)
np.save(D + "face_hold_label.npy", np.where(np.isin(fl, list(have)), fl, 0).astype(np.int16))
W = J["wall"]; W["n_holds"] = len(out); W["problem_ids"] = [p["problem_id"] for p in PL]
W["n_tris_wall"] = int((~np.isin(fl, list(have))).sum()); W["n_tris_holds"] = int(sum(h["n_tris"] for h in out))
W["mesh_note"] = ("벽과 홀드가 한 장으로 이어진 표면 메시(약 26만 삼각형)를 홀드별로 잘라 낸 것. 홀드 조각(parts/H###.ply)은 겉면만 있고 "
                  "벽에 붙은 안쪽 면은 없음. face_hold_label.npy 로 wall_cm_full.ply 의 면마다 홀드 번호(0=벽)를 알 수 있음")
json.dump(dict(wall=W, holds=out), open(D + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for p in PL: p["target_hold_ids"] = [h["hold_id"] for h in out if p["problem_id"] in h["problem_ids"]]
for p in PL:                                                     # 시작·탑 홀드는 이 문제에 들어 있는 것만
    for k_ in ("start_hold_ids", "top_hold_ids"): p[k_] = [x for x in p.get(k_) or [] if x in p["target_hold_ids"]]
json.dump(dict(problems=PL), open(D + "sim_export/problems.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.makedirs(D + "sim_export/problems", exist_ok=True)
for f in os.listdir(D + "sim_export/problems"): os.remove(D + "sim_export/problems/" + f)
for p in PL:
    tg = set(p["target_hold_ids"])
    json.dump(dict(problem=p, wall=W, holds=[dict(hold_id=h["hold_id"], role="target" if h["hold_id"] in tg else "notTarget",
                                                  **{k: v for k, v in h.items() if k != "hold_id"}) for h in out]),
              open(D + f"sim_export/problems/{p['problem_id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(dict(n_ops=len(S3.get("ops", [])), at=__import__("time").strftime("%Y-%m-%dT%H:%M:%S")), open(D + "relief_applied.json", "w"))   # 여기까지의 고침이 메시에 들어감
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for r, _, fs_ in os.walk(D):
        for f in fs_:
            if f in ("relief_mesh.npz", "viewer3d.bin", "viewer3d.json", "relief_applied.json", "holds_meta_base.json", "relief_vlabels.u16", "build_id.txt"): continue          # 화면용 데이터는 빼고
            z.write(os.path.join(r, f), os.path.join("1102-01_final", os.path.relpath(os.path.join(r, f), D)))
print(f"메시 반영 ({src}): 홀드 {len(out)}개 (3D 에서 그린 것 {len(new)}개{': ' + ', '.join(new) if new else ''})"
      + (f", 빠진 홀드 {len(gone)}개: {', '.join(gone)}" if gone else "") + f" · 입구 {n_grip}개 · zip {os.path.getsize(ZIP) / 2**20:.1f} MB")
for p in PL: print(p["problem_id"], p["name"], "target", len(p["target_hold_ids"]), p["target_hold_ids"])
