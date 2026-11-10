"""COLMAP dense 점구름에서 특정 색 홀드(빨강/검정)를 3D 덩어리로 나눠 번호를 매긴다.

1) 벽 패널: RANSAC 평면을 큰 것부터 반복해서 찾는다 (홀드보다 훨씬 큰 평면만).
2) 각 점의 '벽에서 높이' = 가장 가까운 패널 평면까지 거리 (그 패널 범위 안의 점만).
3) 벽보다 튀어나온 점 중 색 조건에 맞는 점 → DBSCAN 으로 홀드 덩어리.
결과: <out>/holds_overview.png (번호 표시), holds.json, holds_points.npz
"""
import argparse, json, os
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv

plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False


def color_mask(rgb, kind):
    hsv = rgb_to_hsv(rgb / 255.0); h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    if kind == "red":
        return ((h < 0.04) | (h > 0.93)) & (s > 0.45) & (v > 0.25)
    if kind == "black":
        return (v < 0.16) & (s < 0.5)
    raise ValueError(kind)


def _cams(txt):
    from hold_relief import qvec2rot
    L = [l for l in open(os.path.join(txt, "images.txt")) if not l.startswith("#")][::2]
    out = []
    for l in L:
        t = l.split(); R = qvec2rot(np.array(t[1:5], float)); out.append((R, np.array(t[5:8], float)))
    return out


def cam_up(txt):
    """사진 위쪽 방향의 평균 (월드 좌표) — 개요 그림을 사진처럼 세우는 데 쓴다."""
    return np.mean([-R.T @ [0, 1, 0] for R, _ in _cams(txt)], 0)


ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sparse-txt", help="COLMAP TXT 모델 (개요 그림 방향용)")
ap.add_argument("--colors", default="red,black")
ap.add_argument("--min-pts", type=int, default=150)
a = ap.parse_args()

pc = o3d.io.read_point_cloud(a.ply)
pc, _ = pc.remove_statistical_outlier(20, 2.0)
P, C = np.asarray(pc.points), (np.asarray(pc.colors) * 255).astype(np.uint8)
span = np.linalg.norm(np.percentile(P, 98, 0) - np.percentile(P, 2, 0))
print("points", len(P), "span", round(span, 3))

# 1) 패널 평면
thr = span * 0.006
rest = np.arange(len(P)); planes = []
while len(rest) > 0.05 * len(P) and len(planes) < 8:
    sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[rest]))
    pm, inl = sub.segment_plane(thr, 3, 3000)
    if len(inl) < 0.04 * len(P): break
    planes.append((np.array(pm), rest[inl])); rest = np.delete(rest, inl)
print("panels", [len(i) for _, i in planes])

# 2) 벽에서 높이: 각 점마다 '자기 주변 패널 점'이 가장 많은 평면 기준
from scipy.spatial import cKDTree
pidx = np.full(len(P), -1)
for k, (_, inl) in enumerate(planes): pidx[inl] = k
pin = np.where(pidx >= 0)[0]
_, nn = cKDTree(P[pin]).query(P, k=15, workers=-1)          # 주변 패널 점 15개의 다수결
own = np.array([np.bincount(r).argmax() for r in pidx[pin][nn]])
PL = np.array([p for p, _ in planes])
hgt = np.einsum("ij,ij->i", P, PL[own, :3]) + PL[own, 3]
# 평면 법선 방향을 '튀어나온 쪽 = +' 로: 패널에 안 속한 점의 높이 중앙값이 + 가 되게
for k, (pm, _) in enumerate(planes):
    m = (own == k) & (pidx < 0)
    if m.any() and np.nanmedian(hgt[m]) < 0: hgt[own == k] *= -1; planes[k] = (-pm, planes[k][1])

# 3) 색 + 튀어나옴 → 덩어리
out = []
os.makedirs(a.out, exist_ok=True)
allP, allL = [], []
for kind in a.colors.split(","):
    m = color_mask(C, kind) & (hgt > thr * 0.5)
    idx = np.where(m)[0]
    if len(idx) < a.min_pts: continue
    sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[idx]))
    lab = np.array(sub.cluster_dbscan(eps=span * 0.008, min_points=15))
    for l in range(lab.max() + 1):
        ii = idx[lab == l]
        if len(ii) < a.min_pts: continue
        k = np.bincount(own[ii][own[ii] >= 0]).argmax() if (own[ii] >= 0).any() else -1
        ext = np.ptp(P[ii], 0)
        out.append(dict(color=kind, n=len(ii), panel=int(k), center=P[ii].mean(0).tolist(),
                        size=float(np.sort(ext)[-1]), max_h=float(np.nanpercentile(hgt[ii], 98)), idx=ii))
out.sort(key=lambda d: (d["color"], -d["center"][1]))
for i, d in enumerate(out, 1): d["id"] = f"{'R' if d['color'] == 'red' else 'K'}{i}"
# 번호 다시 (색마다 1부터)
for kind, pre in (("red", "R"), ("black", "K")):
    for j, d in enumerate([d for d in out if d["color"] == kind], 1): d["id"] = f"{pre}{j}"

# 개요 그림: 가장 큰 패널 법선 방향에서 본 정사영
n0 = planes[0][0][:3]; n0 = n0 / np.linalg.norm(n0)
up = cam_up(a.sparse_txt) if a.sparse_txt else np.array([0, -1, 0.])
up = up - (up @ n0) * n0; up /= np.linalg.norm(up)
x = np.cross(up, n0); x /= np.linalg.norm(x); y = np.cross(n0, x)   # n0 은 '튀어나온 쪽' → x = 벽 앞에서 본 오른쪽
u, v = P @ x, P @ y
fig, ax = plt.subplots(figsize=(14, 14))
ax.scatter(u, v, c=C / 255, s=0.15)
for d in out:
    c = np.array(d["center"]); ax.text(c @ x, c @ y, d["id"], fontsize=13, weight="bold",
                                        color="white", ha="center", va="center",
                                        bbox=dict(boxstyle="round,pad=0.15", fc="red" if d["color"] == "red" else "black", alpha=.8))
ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"홀드 번호 (빨강 R, 검정 K) · 패널 {len(planes)}개")
fig.savefig(os.path.join(a.out, "holds_overview.png"), dpi=70, bbox_inches="tight"); plt.close(fig)

np.savez_compressed(os.path.join(a.out, "holds_points.npz"), P=P, C=C, hgt=hgt, own=own,
                    planes=np.array([p for p, _ in planes]),
                    **{f"idx_{d['id']}": d["idx"] for d in out})
json.dump([{k: v for k, v in d.items() if k != "idx"} for d in out],
          open(os.path.join(a.out, "holds.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for d in out: print(d["id"], d["n"], "panel", d["panel"], "size %.3f maxh %.3f" % (d["size"], d["max_h"]))
