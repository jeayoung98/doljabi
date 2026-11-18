"""편집기 메시(7단계) 면 라벨을 holds_3d 윤곽으로 다시 매기고, 그 라벨을 넣은 hold_editor.html 을 만든다.

python -I relabel_from_holds3d.py <wallmesh_1102> <aligned> <hold_editor.html 원본>
- holds_3d 윤곽(패널 평면 m) 안 + 그 패널 평면에서 -6cm ~ (돌출+6cm) 안의 면 = 1000 + holds_3d id
- 윤곽이 겹치면 작은 윤곽이 이긴다 (볼륨 위 홀드)
- 윤곽 밖 면은 원래 편집기 라벨 그대로 (1~75 = holds_3d 에 없는 덩어리, 검토 대상)
결과: <wallmesh_1102>/registration/facehold_holds3d.npy, relabel_report.txt, <wallmesh_1102>/hold_editor_holds3d.html
"""
import sys, os, json, re, base64
from collections import Counter
import numpy as np
import open3d as o3d
from matplotlib.path import Path

MESH, AL, HTML = sys.argv[1:4]
OUT = os.path.join(MESH, "registration")
T = np.array(json.load(open(os.path.join(OUT, "transform.json"), encoding="utf-8"))["M_mesh_cm_to_frame_m"])
pan = {p["id"]: p for p in json.load(open(os.path.join(AL, "wall_frame.json"), encoding="utf-8"))["panels"]}
holds = json.load(open(os.path.join(AL, "holds_3d.json"), encoding="utf-8"))["holds"]

m = o3d.io.read_triangle_mesh(os.path.join(MESH, "7_편집기원본_10만.ply"))
V = np.asarray(m.vertices) @ T[:3, :3].T + T[:3, 3]          # frame m
F = np.asarray(m.triangles)
old = np.load(os.path.join(MESH, "7_편집기원본_10만_facehold.npy")).astype(np.int32)
assert len(old) == len(F)

uvw = {}
for i, p in pan.items():
    d = V - np.array(p["origin"])
    uvw[i] = np.stack([d @ p["x"], d @ p["y"], d @ p["normal"]], 1)

new = old.copy()
best_area = np.full(len(F), np.inf)
hit = Counter()
for h in holds:
    poly = np.array(h["outline_panel_m"]); q = uvw[h["panel"]]
    area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
    lo, hi = poly.min(0), poly.max(0)
    top = max(h["relief_max_cm"] or 0, 3) / 100 + 0.06
    ok = (q[:, 0] >= lo[0]) & (q[:, 0] <= hi[0]) & (q[:, 1] >= lo[1]) & (q[:, 1] <= hi[1]) & (q[:, 2] > -0.06) & (q[:, 2] < top)
    cand = np.where(ok)[0]
    if not len(cand): continue
    ok[cand] = Path(poly).contains_points(q[cand, :2])
    inside = np.where(ok[F].all(1))[0]   # 꼭짓점 셋 다 윤곽 안 (구멍 메움의 길쭉한 부채꼴 삼각형 제외)
    if not len(inside):                  # 삼각형보다 작은 홀드는 꼭짓점 하나라도 안이면
        inside = np.where(ok[F].any(1))[0]
    win = inside[area < best_area[inside]]
    new[win] = 1000 + h["id"]; best_area[win] = area; hit[h["id"]] = len(win)

log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)
say(f"holds_3d {len(holds)}개 중 면을 받은 것 {sum(1 for h in holds if hit[h['id']] > 0)}개")
say("면을 못 받은 holds_3d id (메시 밖):", sorted(h["id"] for h in holds if hit[h["id"]] == 0))
say(f"면: 벽 {np.sum(old == 0)} → {np.sum(new == 0)}, holds_3d 라벨 {np.sum(new >= 1000)}, 옛 라벨 남음 {np.sum((new > 0) & (new < 1000))}")
say(f"벽이던 면이 홀드로 바뀐 것 {np.sum((old == 0) & (new >= 1000))}")
left = Counter(new[(new > 0) & (new < 1000)].tolist()); tot = Counter(old[old > 0].tolist())
say("옛 편집기 홀드별 남은 면 (남은/원래), 많은 순:")
for k, v in sorted(left.items(), key=lambda x: -x[1]):
    say(f"  {k:3d}: {v:5d}/{tot[k]:5d}")

np.save(os.path.join(OUT, "facehold_holds3d.npy"), new.astype(np.int16))
open(os.path.join(OUT, "relabel_report.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")

# 편집기 HTML 에 새 라벨 넣기 (window.EDIT.lab = Int16 base64)
src = open(HTML, encoding="utf-8").read()
mlab = re.search(r'"lab": "([A-Za-z0-9+/=]+)"', src)
assert np.array_equal(np.frombuffer(base64.b64decode(mlab.group(1)), np.int16), old.astype(np.int16)), "HTML 라벨이 npy 와 다름"
b64 = base64.b64encode(new.astype("<i2").tobytes()).decode()
src = src[:mlab.start(1)] + b64 + src[mlab.end(1):]
src = src.replace(json.dumps("1102 암장 빨강·검정 벽 · 홀드 편집")[1:-1], json.dumps("1102 A벽 · holds_3d 라벨 (1000+id)")[1:-1], 1)
open(os.path.join(MESH, "hold_editor_holds3d.html"), "w", encoding="utf-8").write(src)
say("saved", os.path.join(MESH, "hold_editor_holds3d.html"))
