"""4번 벽 문제 홀드에 '입구(걸리는 턱) + 깊이'를 긋는 화면(grips4.html)용 자료를 만든다. 11/13 부터 문제 4개(검정 A · 빨강 · 검정 B · 파랑)의 홀드를 한 화면에.
계수 정하는 방식은 그대로: 사람은 입구가 어디인지(선)와 얼마나 깊은지(단계)만 지정 → apply_grips4.py 가 grips / grip_dirs(coef) 로 바꿔 시뮬 파일에 넣음.
읽는 것: out/mesh3d/bkred_1102/final_wall4_v3/ (export_wall4_v3.py 가 만든 것. 주하에게 준 final_wall4/, final_wall4_v2/ 는 안 건드림).
만드는 것: tripo/grips4/data.json, data.bin (어느 문제에든 든 홀드 + 벽)
사용: python scripts/mesh3d/grips4_export.py"""
import json, os, numpy as np, open3d as o3d
B = "out/mesh3d/bkred_1102/"; SRC = B + "final_wall4_v3/"; OUT = B + "tripo/grips4/"; os.makedirs(OUT, exist_ok=True)
W = json.load(open(SRC + "sim_export/holds_wall_cm.json", encoding="utf-8")); PR = json.load(open(SRC + "sim_export/problems.json", encoding="utf-8"))["problems"]; fp = W["wall"]["floor_plane"]
KO = dict(red="빨강", black="검정", gray="회색", yellow="노랑", orange="주황", green="초록", blue="파랑", mint="민트", pink="분홍", white="흰색", purple="보라"); SHORT = {p["problem_id"]: p["name"].split(" (")[0].replace(" 홀드 문제", "") for p in PR}
def load(p): m = o3d.io.read_triangle_mesh(p); return np.asarray(m.vertices), np.asarray(m.triangles), (np.asarray(m.vertex_colors)[0] if m.has_vertex_colors() else np.array([0.6, 0.6, 0.6]))
T = [h for h in W["holds"] if h["problem_ids"]]; xs = np.array([h["center_cm"][0] for h in W["holds"]]); x1, x2 = np.percentile(xs, [33, 67]); buf, holds, v0, f0 = [], [], 0, 0
for h in sorted(T, key=lambda h: (min(h["problem_ids"]), -(np.array(fp["normal"]) @ np.array(h["center_cm"])))):      # 문제 순서, 그 안에서는 위에서 아래로
    V, F, rgb = load(SRC + h["file"]); tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n = fn.sum(0); n /= np.linalg.norm(n) + 1e-9; n = n if n @ np.array(h["wall_normal"]) > 0 else -n
    hgt = float(np.array(fp["normal"]) @ np.array(h["center_cm"]) - fp["offset_cm"]); x = h["center_cm"][0]; tags = []
    for p in PR:
        if p["problem_id"] in h["problem_ids"]: tags.append(SHORT[p["problem_id"]] + (" 시작" if h["hold_id"] in p["start_hold_ids"] else " 탑" if h["hold_id"] in p["top_hold_ids"] else ""))
    desc = "%s · %s · 바닥에서 %dcm" % (KO.get(h["color"], h["color"]), "왼쪽" if x < x1 else "오른쪽" if x > x2 else "가운데", round(hgt / 10) * 10) + ("" if h["place_name"].startswith("H") and "(" not in h["place_name"] else " · " + h["place_name"])
    holds.append(dict(hold_id=h["hold_id"], source_id=h["source_id"], name=h["source_id"] or h["hold_id"], desc=desc, tags=tags, probs=h["problem_ids"], rgb=[round(float(c), 3) for c in rgb], center_cm=h["center_cm"], n=np.round(n, 4).tolist(), v0=v0, nv=len(V), f0=f0, nf=len(F))); buf.append((V, F)); v0 += len(V); f0 += len(F)
WV, WF, _ = load(SRC + "parts/wall.ply")
with open(OUT + "data.bin", "wb") as f:
    for V, F in buf: f.write(V.astype(np.float32).tobytes())
    for V, F in buf: f.write(F.astype(np.uint32).tobytes())
    f.write(WV.astype(np.float32).tobytes()); f.write(WF.astype(np.uint32).tobytes())
json.dump(dict(wall_id=W["wall"]["wall_id"], problem_id="all", name="4번 벽 문제 %d개" % len(PR), problems=[dict(id=p["problem_id"], name=SHORT[p["problem_id"]], color=p["display_color"], n=len(p["target_hold_ids"])) for p in PR], gravity=W["wall"]["gravity_unit_in_wall_frame"], source=W["wall"].get("source"), holds=holds, nv=v0, nf=f0, wall=dict(nv=len(WV), nf=len(WF))),
          open(OUT + "data.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"문제 홀드 {len(holds)}개 (꼭짓점 {v0}, 면 {f0}), 벽 면 {len(WF)} → {OUT}  ({os.path.getsize(OUT + 'data.bin') / 2**20:.1f} MB)")
for p in PR: print("  %s %d개" % (SHORT[p["problem_id"]], len(p["target_hold_ids"])))
