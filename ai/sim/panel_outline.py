"""벽 판마다 실제 벽 표면이 있는 영역(판 좌표 2D 다각형)을 Polycam 벽 메시에서 구한다.

python -I panel_outline.py <aligned> <out.json>
판 평면 3cm 안·면 방향이 판과 같은(cos>0.9) 면의 점 → 판 좌표 (u, v) → 2D 볼록 껍질.
wall_frame 의 extent 직사각형과 넓이를 비교해서, 직사각형 판이 실제 벽 밖으로 얼마나 나가는지 본다.
"""
import sys, os, json
import numpy as np
import trimesh
from scipy.spatial import ConvexHull

AL, OUT = sys.argv[1:3]
wf = json.load(open(os.path.join(AL, "wall_frame.json"), encoding="utf-8"))
pan = {p["id"]: {k: np.array(v) if isinstance(v, list) else v for k, v in p.items()} for p in wf["panels"]}
M = trimesh.util.concatenate([trimesh.load(os.path.join(AL, s), force="mesh") for s in wf["source"]])
P, _fi = trimesh.sample.sample_surface(M, 400_000, seed=0); N = M.face_normals[_fi]
res = {}
for i, p in pan.items():
    d = P - p["origin"]; w = d @ p["normal"]
    k = (np.abs(w) < 0.03) & (np.abs(N @ p["normal"]) > 0.9)
    uv = np.stack([d[k] @ p["x"], d[k] @ p["y"]], 1)
    # 판 extent 안쪽만 (다른 판 영역이 같은 평면 근처를 지나가는 것 방지)
    ex, ey = p["extent_x"], p["extent_y"]
    uv = uv[(uv[:, 0] >= ex[0]) & (uv[:, 0] <= ex[1]) & (uv[:, 1] >= ey[0]) & (uv[:, 1] <= ey[1])]
    hull = ConvexHull(uv); poly = uv[hull.vertices]
    rect = np.ptp(ex) * np.ptp(ey)
    res[i] = {"outline_uv_m": poly.round(4).tolist(), "hull_area_m2": round(hull.volume, 3), "rect_area_m2": round(rect, 3), "n_pts": int(len(uv))}
    print(f"panel {i}: 점 {len(uv)}, 실제 벽 볼록 껍질 {hull.volume:.2f} m² / extent 직사각형 {rect:.2f} m² ({hull.volume / rect * 100:.0f}%)")
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
