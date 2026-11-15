"""4번 벽 전달 폴더 2판(final_wall4_v2): 홀드를 '벽 위로 올라온 부분'만으로 만든 통합본. 처음 보낸 것(final_wall4, 1102-01_4번벽_빨강문제_시뮬전달.zip)을 대신한다.
  (11/12 사용자: '벽 뒤에 밀어 넣어서 벽 위에 올라온 걸로만 기준으로 해야 해' → '첫 번째로 보낸 거 아예 버리고 두 번째 걸로 진행할 수 있게 줘')
  처음 판은 벽 속에 완전히 묻힌 삼각형만 빼고 벽을 가로지르는 삼각형은 통째로 남겨서, 홀드 메시에 벽 속 부분이 섞여 있었다 (겉넓이 기준 0~45%).
  하는 일 (처음 판 폴더는 읽기만 하고 새 폴더에 쓴다):
    1. final_wall4 를 final_wall4_v2 로 복사 (입구·문제·중력·바닥·마찰은 그대로 따라옴)
    2. 홀드 84개를 벽 표면에서 잘라 parts/<hold_id>.ply 를 바꿈 (wallclip.py), 크기 값(center, bbox, width, height, protrusion, n_tris)을 다시 계산
    3. wall_cm_full.ply, face_hold_label.npy 를 자른 홀드로 다시 만듦 (홀드 순서와 번호는 처음 판과 같음)
    4. check_roles.png 다시 그림
    5. push_faces.py --final (2판 폴더) : 누르는 면·벽 판을 자른 메시로 다시 계산, check_push_faces.jpg
    6. make_handover4.py (WALL4_DIR, WALL4_TOP) : HANDOVER.md 를 2판 값으로 다시 만듦
    7. zip → out/mesh3d/1102-01_4번벽_빨강문제_시뮬전달_v2.zip (맨 위 폴더 1102-01_wall4_final_v2/)
사용: python scripts/mesh3d/build_wall4_v2.py
"""
import os, sys
if os.environ.get("WALL4_ALLOW_OVERWRITE") != "1": sys.exit("이 스크립트는 주하에게 이미 준 폴더(final_wall4_v2/ 와 v2 zip)를 덮어씁니다. 11/13 부터는 final_wall4_v3/ 를 씁니다 (export_wall4_v3.py). 정말 다시 만들려면 WALL4_ALLOW_OVERWRITE=1 을 주고 돌리세요.")
import glob, json, os, shutil, subprocess, sys, zipfile
import numpy as np, cv2, open3d as o3d, trimesh
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from wallclip import WallSurface, clip_above

B = "out/mesh3d/bkred_1102/"; D0 = B + "final_wall4/"; D = B + "final_wall4_v2/"; PID = "1102-01-P2"; ZIP = "out/mesh3d/1102-01_4번벽_빨강문제_시뮬전달_v2.zip"; TOP = "1102-01_wall4_final_v2"
PALN = dict(red=[200, 52, 48], black=[66, 66, 70], gray=[128, 128, 132], yellow=[236, 196, 60], orange=[236, 140, 50], green=[98, 150, 80], blue=[62, 104, 188], mint=[120, 200, 190], pink=[236, 140, 170], white=[232, 232, 226], purple=[140, 90, 190])
if os.path.isdir(D): shutil.rmtree(D)
shutil.copytree(D0, D); S = D + "sim_export/"
P0 = json.load(open(D0 + f"sim_export/problems/{PID}.json", encoding="utf-8")); WS = WallSurface(D0 + P0["wall"]["mesh_wall"]); area = lambda V, F: float(trimesh.Trimesh(V, F, process=False).area)

# ---- 2. 홀드를 벽 표면에서 자르고 크기 값을 다시 계산
new, mesh = {}, {}
for h in P0["holds"]:
    m = o3d.io.read_triangle_mesh(D0 + h["file"]); V, F = np.asarray(m.vertices), np.asarray(m.triangles); rgb = np.asarray(m.vertex_colors)[0]; X, f = V, F
    for _ in range(2): X, f = clip_above(X, f, WS.sd(X))
    assert len(f) >= 20, h["hold_id"]
    mm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(X), o3d.utility.Vector3iVector(f)); mm.vertex_colors = o3d.utility.Vector3dVector(np.tile(rgb, (len(X), 1))); mm.compute_vertex_normals(); o3d.io.write_triangle_mesh(D + h["file"], mm, write_ascii=False)
    n = np.array(h["wall_normal"], float); n /= np.linalg.norm(n); wp = np.array(h["wall_point_cm"], float); e1 = np.array([1.0, 0, 0]) - n[0] * n; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); a, b_, hh = (X - wp) @ e1, (X - wp) @ e2, (X - wp) @ n      # export_wall4.py 와 같은 식
    new[h["hold_id"]] = dict(center_cm=np.round(X.mean(0), 2).tolist(), bbox_min_cm=np.round(X.min(0), 2).tolist(), bbox_max_cm=np.round(X.max(0), 2).tolist(), width_cm=round(float(a.max() - a.min()), 1), height_cm=round(float(b_.max() - b_.min()), 1),
                             protrusion_cm=round(float(hh.max()), 1), n_tris=int(len(f)), cut_below_wall_ratio=round(1 - area(X, f) / area(V, F), 3))
    mesh[h["face_label"]] = (X, f, rgb)

# ---- 3. 전체 메시 + 면 번호 (홀드 순서와 번호는 처음 판 그대로)
lab0 = np.load(D0 + "face_hold_label.npy"); u, first = np.unique(lab0, return_index=True); order = [int(k) for k in u[np.argsort(first)] if k != 0]; assert sorted(order) == sorted(mesh)
wm = o3d.io.read_triangle_mesh(D0 + P0["wall"]["mesh_wall"]); WV, WF = np.asarray(wm.vertices), np.asarray(wm.triangles); assert (lab0[:len(WF)] == 0).all() and (lab0[len(WF):] != 0).all()
allV, allF, lab, col, off = [WV], [WF], [np.zeros(len(WF), np.int32)], [np.tile(np.array([150, 150, 150]) / 255.0, (len(WV), 1))], len(WV)
for k in order:
    X, f, rgb = mesh[k]; allV.append(X); allF.append(f + off); lab.append(np.full(len(f), k, np.int32)); col.append(np.tile(rgb, (len(X), 1))); off += len(X)
V, F, L = np.concatenate(allV), np.concatenate(allF), np.concatenate(lab); np.save(D + "face_hold_label.npy", L)
m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F)); m.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(col)); m.compute_vertex_normals(); o3d.io.write_triangle_mesh(D + "wall_cm_full.ply", m, write_ascii=False)

# ---- JSON 고치기 (push_faces 는 5번에서 다시 들어감)
NOTE = "벽은 평평한 판 5장으로 정리한 깨끗한 벽 메시. 홀드는 조각마다 따로 된 메시(받은 3D(Tripo) 모양·우리 3D 모양·사진 보고 새로 만든 모양 가운데 사람이 고른 것)를 벽 위에 놓은 것이고, 벽 표면에서 잘라 벽 위로 올라온 부분만 남김 (높이를 맞추려고 조각을 벽 속으로 밀어 넣어 두었기 때문). 홀드와 벽은 이어져 있지 않음. face_hold_label.npy 로 wall_cm_full.ply 의 면마다 홀드 번호(0=벽, 우리 번호가 없는 받은 조각은 5000 이상)를 알 수 있음"
for fn in [S + "holds_wall_cm.json"] + sorted(glob.glob(S + "problems/*.json")):
    J = json.load(open(fn, encoding="utf-8")); assert "벽 속에 묻힌 부분은 잘라 냄" in J["wall"]["mesh_note"]
    J["wall"].update(n_tris_holds=int(len(F) - len(WF)), mesh_note=NOTE, data_version=2, data_version_note="2판: 홀드 메시를 벽 표면에서 잘라 벽 위로 올라온 부분만 남기고, 그 메시로 홀드 크기 값과 누르는 면을 다시 계산함. 처음 판(1102-01_4번벽_빨강문제_시뮬전달.zip)을 대신함")
    for h in J["holds"]: h.update(new[h["hold_id"]])
    json.dump(J, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
J = json.load(open(S + "problems.json", encoding="utf-8"))
for p in J["problems"]: p["note"] = p.get("note", "") + " | 2판: 홀드는 벽 위로 올라온 부분만"
json.dump(J, open(S + "problems.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for fn in sorted(glob.glob(S + "problems/*.json")):
    J = json.load(open(fn, encoding="utf-8")); J["problem"]["note"] = J["problem"].get("note", "") + " | 2판: 홀드는 벽 위로 올라온 부분만"; json.dump(J, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---- 4. 확인 그림 (export_wall4.py 와 같은 그림)
P = json.load(open(S + f"problems/{PID}.json", encoding="utf-8")); holds = P["holds"]; prob = P["problem"]
SC = 3.0; lo = V[:, :2].min(0) - 5; W_, H_ = [int(x) for x in np.ceil((V[:, :2].max(0) + 5 - lo) * SC)]; im = np.full((H_, W_, 3), 228, np.uint8); px = lambda Z: np.stack([(Z[:, 0] - lo[0]) * SC, H_ - 1 - (Z[:, 1] - lo[1]) * SC], 1).astype(np.int32)
for h in sorted(holds, key=lambda h: h["center_cm"][2]):
    X, f, _ = mesh[h["face_label"]]; mk = np.zeros((H_, W_), np.uint8); cv2.fillPoly(mk, [t for t in px(X)[f]], 1); t_ = h["role"] == "target"; c_ = np.array([48, 52, 215]) if t_ else (0.5 * np.array(PALN[h["color"]])[::-1] + 0.5 * 228); im[mk > 0] = c_
    cn, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cn, -1, (0, 0, 120) if t_ else (150, 150, 150), 2 if t_ else 1)
for h in holds:
    if h["role"] == "target":
        c = px(np.array([h["center_cm"]]))[0]; t = (h["source_id"] or h["hold_id"]) + (" start" if h["hold_id"] in prob["start_hold_ids"] else " top" if h["hold_id"] in prob["top_hold_ids"] else "")
        cv2.putText(im, t, (int(c[0]) - 16, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4); cv2.putText(im, t, (int(c[0]) - 16, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
cv2.imencode(".png", im)[1].tofile(D + "check_roles.png")

# ---- 5~6. 누르는 면·벽 판, 인수인계 문서
run = lambda args, env=None: subprocess.run([sys.executable, "-X", "utf8"] + args, check=True, env=dict(os.environ, **(env or {})))      # make_handover4.py 는 WALL4_DIR 을 받으므로 2판 폴더에만 씀
run([os.path.join(HERE, "push_faces.py"), "--final", D, "--problem", PID, "--check", D + "check_push_faces.jpg"])
run([os.path.join(HERE, "make_handover4.py")], dict(WALL4_DIR=D, WALL4_TOP=TOP))

# ---- 7. zip
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for r, _, fs in os.walk(D):
        for f in fs: z.write(os.path.join(r, f), (TOP + "/" + os.path.relpath(os.path.join(r, f), D)).replace("\\", "/"))
P = json.load(open(S + f"problems/{PID}.json", encoding="utf-8")); cut = np.array([h["cut_below_wall_ratio"] for h in P["holds"]]); T = [h for h in P["holds"] if h["role"] == "target"]
print("2판: %s (%.1f MB, 파일 %d개) · 홀드 %d개 (잘린 비율 0~%d%%, 10%% 넘는 것 %d개) · 삼각형 벽 %d + 홀드 %d (처음 판 %d) · 빨강 %d개의 누르는 면 %d개 (처음 판 %d개) · 입구 %d개" % (
    ZIP, os.path.getsize(ZIP) / 2**20, len(zipfile.ZipFile(ZIP).namelist()), len(P["holds"]), round(100 * cut.max()), int((cut >= 0.1).sum()), len(WF), len(F) - len(WF), P0["wall"]["n_tris_holds"],
    len(T), sum(len(h["push_faces"]) for h in T), sum(len(h.get("push_faces", [])) for h in P0["holds"]), sum(len(h["grips"]) for h in P["holds"])))
