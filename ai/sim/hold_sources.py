"""홀드마다 쓸 수 있는 메시 소스 비교: 윤곽 안 점 밀도·윤곽 덮임 비율.

python -I hold_sources.py <aligned> <wallmesh_1102> <out.json>
소스: holds_3d 가 쓴 원본(hold scan 또는 Polycam), 이번 비디오 메시(5단계, transform.json 으로 frame m).
"""
import sys, os, json
import numpy as np
import trimesh
from matplotlib.path import Path

AL, WM, OUT = sys.argv[1:4]
wf = json.load(open(os.path.join(AL, "wall_frame.json"), encoding="utf-8"))
pan = {p["id"]: {k: np.array(v) if isinstance(v, list) else v for k, v in p.items()} for p in wf["panels"]}
holds = json.load(open(os.path.join(AL, "holds_3d.json"), encoding="utf-8"))["holds"]
T = np.array(json.load(open(os.path.join(WM, "registration", "transform.json"), encoding="utf-8"))["M_mesh_cm_to_frame_m"])

src = {}
for s in sorted({h["source"] for h in holds}):
    src[s] = trimesh.load(os.path.join(AL, s), force="mesh")
vm = trimesh.load(os.path.join(WM, "5_cm_30만.ply"), process=False); vm.apply_transform(T)
src["video_5"] = vm
res_mm = {s: float(np.median(src[s].edges_unique_length)) * 1000 for s in src}
print("source edge median mm", {k: round(v, 1) for k, v in res_mm.items()})

def cover(M, h):  # 표면을 5mm 간격으로 샘플해서 셈 (꼭짓점만 세면 성긴 메시가 덜 덮인 걸로 나옴)
    p = pan[h["panel"]]; c = np.array(h["centroid"])
    near = np.linalg.norm(M.vertices - c, axis=1) < max(h["size_cm"]) / 100 + 0.1
    fm = near[M.faces].any(1)
    if not fm.any(): return 0, 0.0
    sub = M.submesh([np.where(fm)[0]], append=True)
    V, _ = trimesh.sample.sample_surface(sub, max(200, int(sub.area / 25e-6)), seed=0)
    d = V - p["origin"]; u, v, w = d @ p["x"], d @ p["y"], d @ p["normal"]
    poly = np.array(h["outline_panel_m"]); lo, hi = poly.min(0), poly.max(0)
    top = max(h["relief_max_cm"], 1) / 100 + 0.03
    k = np.where((u >= lo[0] - .01) & (u <= hi[0] + .01) & (v >= lo[1] - .01) & (v <= hi[1] + .01) & (w > -0.01) & (w < top))[0]
    k = k[Path(poly).contains_points(np.stack([u[k], v[k]], 1))]
    # 윤곽을 1cm 격자로 나눠 점이 있는 칸 비율
    g = 0.01; xs = np.arange(lo[0], hi[0], g) + g / 2; ys = np.arange(lo[1], hi[1], g) + g / 2
    X, Y = np.meshgrid(xs, ys); cells = np.stack([X.ravel(), Y.ravel()], 1); cells = cells[Path(poly).contains_points(cells)]
    if not len(cells): return 0, 0.0
    hit = set(map(tuple, np.floor((np.stack([u[k], v[k]], 1) - lo) / g).astype(int)))
    own = np.floor((cells - lo) / g).astype(int)
    return int(len(k)), float(np.mean([tuple(c) in hit for c in own]))

rows = []
for h in holds:
    r = {"id": h["id"], "panel": h["panel"], "class": h["class"], "holds3d_source": h["source"]}
    for s in (h["source"], "video_5"):
        n, c = cover(src[s], h)
        r[s if s == "video_5" else "own"] = {"n": n, "cover": round(c, 2), "res_mm": round(res_mm[s], 1)}
    rows.append(r)
json.dump(rows, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

def best(r):  # 덮임 0.6 이상 중 해상도 좋은 것, 없으면 덮임 큰 것
    c = [(k, r[k]) for k in ("own", "video_5") if r[k]["cover"] >= 0.6]
    return min(c, key=lambda x: x[1]["res_mm"])[0] if c else max(("own", "video_5"), key=lambda k: r[k]["cover"])
from collections import Counter
print("best source:", Counter((r["holds3d_source"][:9] if best(r) == "own" else "video_5") for r in rows))
print("cover>=0.6 none:", [r["id"] for r in rows if max(r["own"]["cover"], r["video_5"]["cover"]) < 0.6])
