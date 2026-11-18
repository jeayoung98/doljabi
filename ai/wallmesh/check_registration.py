"""register_wallmesh.py 결과 검증: 벽 면 법선(홀드 제외) vs 패널 법선, 안 맞은 holds_3d 위치."""
import sys, os, json
import numpy as np
import open3d as o3d
MESH, AL = sys.argv[1], sys.argv[2]
T = np.array(json.load(open(os.path.join(MESH, "registration/transform.json"), encoding="utf-8"))["M_mesh_cm_to_frame_cm"])
R = T[:3, :3] / np.cbrt(np.linalg.det(T[:3, :3]))
print("scale", round(float(np.cbrt(np.linalg.det(T[:3, :3]))), 4))
wf = json.load(open(os.path.join(AL, "wall_frame.json"), encoding="utf-8")); pan = {p["id"]: np.array(p["normal"]) for p in wf["panels"]}
for name in ["5_cm_30만.ply", "6-1_벽홀드나눔/wall.ply"]:  # 5 는 홀드 면 포함, 6-1 wall 은 벽만
    m = o3d.io.read_triangle_mesh(os.path.join(MESH, name)); V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); a = np.linalg.norm(n, axis=1); n = (n / a[:, None]) @ R.T
    best = np.argmax(np.stack([np.abs(n @ pan[i]) for i in range(4)], 1), 1); ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(n * np.stack([pan[i] for i in best]), 1)), 0, 1)))
    for i in range(4):
        k = (best == i) & (ang < 20)
        if a[k].sum() == 0: continue
        print(f"{name:24s} panel {i}: area {a[k].sum()/a.sum()*100:4.0f}%, angle to panel normal median {np.median(ang[k]):.1f} deg")
hm = json.load(open(os.path.join(MESH, "registration/hold_map.json"), encoding="utf-8"))
h3 = {h["id"]: h for h in json.load(open(os.path.join(AL, "holds_3d.json"), encoding="utf-8"))["holds"]}
far = [r for r in hm if r["dist_cm"] >= 8]
em = o3d.io.read_triangle_mesh(os.path.join(MESH, "registration/editor_mesh_in_frame_cm.ply")); EV = np.asarray(em.vertices)
lo, hi = EV.min(0), EV.max(0)
print("editor mesh box in frame cm", lo.round(0), hi.round(0))
from collections import Counter
print("far (>=8cm) holds_3d by panel", Counter(r["panel"] for r in far))
for r in sorted(far, key=lambda r: r["dist_cm"]):
    c = np.array(h3[r["holds_3d_id"]]["centroid"]) * 100
    print(f"  id {r['holds_3d_id']:3d} p{r['panel']} dist {r['dist_cm']:6.1f}  centroid {c.round(0)}  wall_xy_m {h3[r['holds_3d_id']]['wall_xy_m']}")
