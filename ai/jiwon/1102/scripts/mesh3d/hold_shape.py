"""확정된 홀드(holds_final.json)마다 3D 모양을 뽑는다.

- 벽면: 홀드 주변(홀드 크기의 0.6~1.6배 거리)의 홀드 아닌 점으로 평면을 맞춘다 (RANSAC). 법선은 카메라 쪽 = 벽 밖.
- 높이 = 벽면에서 튀어나온 거리. 단위는 홀드 긴 변 대비 % (COLMAP 은 실제 cm 를 모름).
- 위에서 본 높이맵 + 옆모습 2개(가로·세로 방향) + 홀드 점 PLY.
결과: <seg>/shape/shape_<id>.png, shape_all.png, shape_summary.json, <id>.ply
"""
import argparse, json, os
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from hold_relief import qvec2rot

plt.rcParams["axes.unicode_minus"] = False

ap = argparse.ArgumentParser()
ap.add_argument("--seg", required=True); ap.add_argument("--sparse-txt", required=True)
ap.add_argument("--cm-per-unit", type=float, default=None, help="폴리캠 LiDAR 정사영과 맞춰 구한 배율 (예: 45.3)")
a = ap.parse_args()
K = a.cm_per_unit
out = os.path.join(a.seg, "shape"); os.makedirs(out, exist_ok=True)

D = np.load(os.path.join(a.seg, "lift_points.npz")); P, C, lab = D["P"], D["C"], D["lab"]
holds = json.load(open(os.path.join(a.seg, "holds_final.json"), encoding="utf-8"))
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")][::2]
cams = []
for l in L:
    t = l.split(); R = qvec2rot(np.array(t[1:5], float)); cams.append((R, -R.T @ np.array(t[5:8], float)))
cam_c = np.mean([c for _, c in cams], 0)
up_w = np.mean([-R[1] for R, _ in cams], 0)               # 사진 위쪽 방향 (월드)

summary, tiles = [], []
for h in holds:
    idx = D["idx_" + h["id"]]; X, XC = P[idx], C[idx]
    c0 = X.mean(0); s = h["size"]
    d = np.linalg.norm(P - c0, axis=1)
    ring = (d > 0.6 * s) & (d < 1.6 * s) & (lab < 0)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[ring]))
    pm, inl = pc.segment_plane(0.01 * s, 3, 2000)
    n = np.array(pm[:3]); n /= np.linalg.norm(n)
    if (cam_c - c0) @ n < 0: n = -n
    hgt = X @ n - (P[ring][inl] @ n).mean()                 # 벽면에서 높이 (월드 단위)
    v_ax = up_w - (up_w @ n) * n; v_ax /= np.linalg.norm(v_ax)  # 벽 위쪽
    u_ax = np.cross(v_ax, n)                                 # 벽 앞에서 본 오른쪽
    u, v = (X - c0) @ u_ax, (X - c0) @ v_ax
    Lw = max(np.ptp(u), np.ptp(v))
    hp = hgt / Lw * 100
    hpc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)); hpc.colors = o3d.utility.Vector3dVector(XC / 255)
    o3d.io.write_point_cloud(os.path.join(out, f"{h['id']}.ply"), hpc)
    row = dict(id=h["id"], color=h["color"], points=int(len(X)),
               height_max_pct=round(float(np.percentile(hp, 98)), 1), height_mean_pct=round(float(np.mean(hp[hp > 0])) if (hp > 0).any() else 0, 1),
               width_over_height=round(float(np.ptp(u) / max(np.ptp(v), 1e-9)), 2),
               wall_fit_rms_pct=round(float(np.sqrt(np.mean(((P[ring][inl] @ n) - (P[ring][inl] @ n).mean()) ** 2)) / Lw * 100), 2))
    if K:
        row.update(width_cm=round(float(np.ptp(u)) * K, 1), height_cm=round(float(np.ptp(v)) * K, 1),
                   protrusion_max_cm=round(float(np.percentile(hgt, 98)) * K, 1))
    summary.append(row)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    sc = ax[0].scatter(u / Lw, v / Lw, c=hp, cmap="turbo", s=2, vmin=0, vmax=max(10, row["height_max_pct"]))
    ax[0].set_aspect("equal"); ax[0].set_title(f"{h['id']} top view (height % of long side)"); fig.colorbar(sc, ax=ax[0], fraction=.04)
    ax[1].scatter(u / Lw, hp / 100, c=XC / 255, s=2); ax[1].axhline(0, color="k", lw=.8); ax[1].set_aspect("equal")
    ax[1].set_title("side view from below (x = left-right)"); ax[1].set_xlabel("left - right")
    ax[2].scatter(v / Lw, hp / 100, c=XC / 255, s=2); ax[2].axhline(0, color="k", lw=.8); ax[2].set_aspect("equal")
    ax[2].set_title("side view from the side (x = down-up)"); ax[2].set_xlabel("down - up")
    cm = f"  |  {row['width_cm']} x {row['height_cm']} cm, sticks out {row['protrusion_max_cm']} cm" if K else ""
    fig.suptitle(f"{h['id']} ({h['color']})  max height {row['height_max_pct']}%  points {len(X)}{cm}")
    fig.tight_layout(); p = os.path.join(out, f"shape_{h['id']}.png"); fig.savefig(p, dpi=70); plt.close(fig)
    tiles.append(Image.open(p)); print(row)

json.dump(summary, open(os.path.join(out, "shape_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
W = max(t.width for t in tiles); sheet = Image.new("RGB", (W, sum(t.height for t in tiles)), "white"); y = 0
for t in tiles: sheet.paste(t, (0, y)); y += t.height
sheet.save(os.path.join(out, "shape_all.png"))
