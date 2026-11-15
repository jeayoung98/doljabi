"""4번 벽 홀드 메시가 실측 표면과 얼마나 다른지 잰다 (읽기만 함. 메시는 고치지 않음).
  실측 = 사진·영상으로 복원한 점 구름 out/mesh3d/bkred_1102/merged_photo_video.ply 를 final/frame.json 으로 벽 좌표(cm)로 옮긴 것.
  견주는 법: 홀드마다 주변 벽 법선 방향으로 내려다본 1cm 칸으로 나눠, 같은 칸에서 메시 겉면 높이(그 칸 꼭짓점의 최고)와 실측 높이(그 칸 점의 90%째)를 뺀다. 높이 = 깨끗한 벽 메시(parts/wall.ply)에서 떨어진 거리.
  내는 값 (홀드마다):
    wall_ref   홀드 둘레 4~12cm 띠의 실측 높이 가운데값. 0 이어야 함. 0 이 아니면 그 자리의 벽 기준면이 실측과 다르거나 홀드가 볼륨·다른 홀드 위에 있음
    top_mesh / top_real   벽에서 가장 높은 곳 (실측은 99.5%째)
    dz_med     같은 칸 높이 차(메시 - 실측)의 가운데값.  + = 메시가 더 두꺼움
    hi% / lo%  메시가 3cm 넘게 높은 칸 / 3cm 넘게 낮은 칸의 비율
    k          두께 배율 추정 = 실측 높이 / 메시 높이 의 가운데값 (메시 높이 3cm 넘는 칸만). 1 보다 작으면 메시를 그만큼 눌러야 함
    cover%     메시 칸 가운데 실측 점이 있는 비율 (낮으면 그 홀드의 비교는 믿기 어려움)
사용: python scripts/mesh3d/check_mesh_vs_real.py [전달 폴더, 기본 out/mesh3d/bkred_1102/final_wall4_v2/]
쓰는 것: out/mesh3d/bkred_1102/mesh_vs_real.csv, check_mesh_vs_real_sections.png (빨강 문제 홀드의 가로·세로 단면)
"""
import csv, json, os, sys
import numpy as np, trimesh, open3d as o3d
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from wallclip import WallSurface

W = "out/mesh3d/bkred_1102/"; D = sys.argv[1] if len(sys.argv) > 1 else W + "final_wall4_v2/"; PID = "1102-01-P2"; TAG = "" if "final_wall4_v2" in D else "_" + os.path.basename(D.rstrip("/")).replace("final_wall4_", "")      # v2 가 아니면 결과 파일 이름에 꼬리표 (예: _v3)
fr = json.load(open(W + "final/frame.json", encoding="utf-8")); Rf = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
P = (np.asarray(o3d.io.read_point_cloud(W + "merged_photo_video.ply").points) - fr["plane_point_world"]) @ Rf.T * fr["cm_per_unit"] - fr["origin_offset_cm"]
J = json.load(open(D + f"sim_export/problems/{PID}.json", encoding="utf-8")); WS = WallSurface(D + "parts/wall.ply"); T = [h for h in J["holds"] if h.get("problem_ids")] if TAG else [h for h in J["holds"] if h["role"] == "target"]; rows = []
fig, ax = plt.subplots(len(T), 2, figsize=(13, 3.0 * len(T))); r = 0
for h in J["holds"]:
    wn = np.array(h["wall_normal"]); wn /= np.linalg.norm(wn); e1 = np.array([1.0, 0, 0]) - wn[0] * wn; e1 /= np.linalg.norm(e1); e2 = np.cross(wn, e1); c = np.array(h["center_cm"])
    V = np.asarray(trimesh.load(D + h["file"], process=False).vertices); uv = np.stack([(V - c) @ e1, (V - c) @ e2], 1); msd = WS.sd(V)
    lo, hi = V.min(0) - 15, V.max(0) + 15; Q = P[((P >= lo) & (P <= hi)).all(1)]; quv = np.stack([(Q - c) @ e1, (Q - c) @ e2], 1); qsd = WS.sd(Q) if len(Q) else np.zeros(0)
    d2 = cKDTree(uv).query(quv)[0] if len(Q) else np.zeros(0); inside = d2 < 0.7; ring = (d2 > 4) & (d2 < 12); key = lambda a: np.floor(a).astype(int); mk, rk = {}, {}
    for k_, z in zip(map(tuple, key(uv)), msd): mk[k_] = max(mk.get(k_, -99), z)
    for k_, z in zip(map(tuple, key(quv[inside])), qsd[inside]): rk.setdefault(k_, []).append(z)
    com = [k_ for k_ in mk if k_ in rk and len(rk[k_]) >= 3]; mz = np.array([mk[k_] for k_ in com]); rz = np.array([np.percentile(rk[k_], 90) for k_ in com]); dz = mz - rz; ok = len(com) >= 30
    row = dict(hold_id=h["hold_id"], source_id=h.get("source_id") or "", role=h["role"], color=h["color"], mesh_detail=h["mesh_detail"], wall_ref=round(float(np.median(qsd[ring])), 1) if ring.sum() > 20 else "", top_mesh=round(float(msd.max()), 1),
               top_real=round(float(np.percentile(qsd[inside], 99.5)), 1) if ok else "", dz_med=round(float(np.median(dz)), 1) if ok else "", hi_pct=round(100 * float((dz > 3).mean())) if ok else "", lo_pct=round(100 * float((dz < -3).mean())) if ok else "",
               k=round(float(np.median(rz[mz > 3] / mz[mz > 3])), 2) if ok and (mz > 3).sum() >= 20 else "", cover_pct=round(100 * len(com) / max(1, len(mk))), u_cm=round(float(np.ptp(uv[:, 0]))), v_cm=round(float(np.ptp(uv[:, 1]))))
    rows.append(row)
    if h in T:
        for k, axis in enumerate((0, 1)):
            o = 1 - axis; a = ax[r, k]; sm = np.abs(uv[:, o]) < 1.0; sq = np.abs(quv[:, o]) < 1.0
            a.scatter(quv[sq, axis], qsd[sq], s=2, c="#1f77b4", label="real (photo+video point cloud)"); a.scatter(uv[sm, axis], msd[sm], s=2, c="#d62728", label="mesh (wall4)"); a.axhline(0, c="k", lw=0.6); a.set_aspect("equal")
            a.set_title("%s %s  %s through hold center  (x = cm along wall, y = cm above wall)" % (h["hold_id"], h.get("source_id") or "", "horizontal section" if axis == 0 else "vertical section"), fontsize=9); a.set_ylim(-4, max(28, msd.max() + 3))
            if r == 0 and k == 0: a.legend(markerscale=5, fontsize=8)
        r += 1
plt.tight_layout(); plt.savefig(W + "check_mesh_vs_real_sections%s.png" % TAG, dpi=55 if TAG else 70)
with open(W + "mesh_vs_real%s.csv" % TAG, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
num = [x for x in rows if x["dz_med"] != ""]; bad = [x for x in num if abs(x["dz_med"]) > 2 or x["hi_pct"] + x["lo_pct"] > 30]
print("홀드 %d개 중 견줄 수 있는 것 %d개 · 눈에 띄게 다른 것(가운데값 차 2cm 넘음 또는 3cm 넘게 다른 칸 30%% 넘음) %d개" % (len(rows), len(num), len(bad)))
for md in sorted({x["mesh_detail"] for x in num}):
    s = [x for x in num if x["mesh_detail"] == md]; print("  %-10s %2d개: 가운데값 차의 가운데값 %+.1fcm, 눈에 띄게 다른 것 %d개" % (md, len(s), np.median([x["dz_med"] for x in s]), sum(x in bad for x in s)))
print("%-7s %-4s %-9s %-7s %-10s %6s %6s %6s %6s %4s %4s %5s %5s" % ("hold", "src", "role", "color", "detail", "wallref", "top_m", "top_r", "dz", "hi%", "lo%", "k", "cov%"))
for x in sorted(rows, key=lambda x: -(abs(x["dz_med"]) if x["dz_med"] != "" else -1)): print("%-7s %-4s %-9s %-7s %-10s %6s %6s %6s %6s %4s %4s %5s %5s" % tuple(str(x[k]) for k in ("hold_id", "source_id", "role", "color", "mesh_detail", "wall_ref", "top_mesh", "top_real", "dz_med", "hi_pct", "lo_pct", "k", "cover_pct")))
