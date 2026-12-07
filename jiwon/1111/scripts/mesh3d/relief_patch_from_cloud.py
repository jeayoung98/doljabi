"""볼륨의 한 영역을 '평면 + 그 위에 얹힌 홀드'로 다시 만들 때 쓸 자료를 원본 점구름에서 뽑는다 (relief_edits.py 의 patch_surface 가 읽음).
  메시는 뭉개졌어도 점구름(merged_photo_video.ply)에는 면과 홀드가 또렷하게 찍혀 있는 곳에 쓴다 (11/11 K2 윗면).
  python relief_patch_from_cloud.py <frame.npz: m n a1 a2> <planes.npy: 면마다 h = a u + b v + c> <poly.npy: 다시 만들 영역 (u, v)> <out.npz> <첫 새 홀드 번호> [볼록하게 할 홀드 순번, 예: 0]
결과 npz: 홀드(덩어리)마다 면 번호 f{i}·면 법선 방향 높이 격자 g{i}(원점 o{i}, 칸 크기 step)·새 번호 k{i}·그 홀드의 점과 색 p{i} c{i}, 면·벽의 색 표본(cu: u v h, cc: rgb)
"""
import json, sys, numpy as np, open3d as o3d
from matplotlib.path import Path
from scipy import ndimage
from sklearn.cluster import DBSCAN
from skimage.morphology import convex_hull_image

B = "out/mesh3d/bkred_1102/"; fr_, pl_, po_, out_, k0 = sys.argv[1:6]; STEP = 0.25; HULL = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else []   # HULL: 바닥 윤곽을 볼록하게 할 홀드 순번
d = np.load(fr_); m, n, a1, a2 = d["m"], d["n"], d["a1"], d["a2"]; PL = np.load(pl_); poly = np.load(po_)
fr = json.load(open(B + "final/frame.json", encoding="utf-8")); R = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
pc = o3d.io.read_point_cloud(B + "merged_photo_video.ply"); P = (np.asarray(pc.points) - fr["plane_point_world"]) @ R.T * fr["cm_per_unit"] - fr["origin_offset_cm"]
X = P - m; U = np.stack([X @ a1, X @ a2, X @ n], 1); near = Path(poly).contains_points(U[:, :2], radius=8) | Path(poly).contains_points(U[:, :2], radius=-8)
U = U[near & (U[:, 2] > -5) & (U[:, 2] < 45)]; C = (np.asarray(pc.colors)[near][(X[near] @ n > -5) & (X[near] @ n < 45)] * 255).astype(np.uint8)
NRM = np.sqrt(1 + (PL[:, :2] ** 2).sum(1)); hh = U[:, :2] @ PL[:, :2].T + PL[:, 2]; res = U[:, 2] - np.maximum(hh.min(1), 0)
s = (res > 0.8) & (res < 18); Q = U[s]; lab = DBSCAN(eps=1.0, min_samples=12).fit(Q).labels_; save = dict(step=STEP, planes=PL); i = 0
for k in np.unique(lab[lab >= 0]):
    q = Q[lab == k]
    if len(q) < 150: continue
    best = None
    for f in range(len(PL)):                                         # 이 덩어리가 얹힌 면: 발(면에 내린 점)이 그 면 영역 안에 가장 많이 떨어지는 면
        dd = (q[:, 2] - (q[:, :2] @ PL[f, :2] + PL[f, 2])) / NRM[f]; ft = q[:, :2] + dd[:, None] * PL[f, :2] / NRM[f]
        on = ((ft @ PL[:, :2].T + PL[:, 2]).argmin(1) == f) & (dd > -0.5); sc = on.mean()
        if best is None or sc > best[0]: best = (sc, f, dd, ft)
    sc, f, dd, ft = best; o = np.floor(ft.min(0) / STEP) * STEP - 6 * STEP; ij = np.floor((ft - o) / STEP).astype(int); sh = ij.max(0) + 7
    G = np.full(sh, np.nan)
    for a, b in np.unique(ij, axis=0): G[a, b] = np.percentile(dd[(ij[:, 0] == a) & (ij[:, 1] == b)], 90)      # 칸마다 바깥 면
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(np.isfinite(G), iterations=4))
    if i in HULL: occ = convex_hull_image(occ)                                                          # 위쪽이 가려져 패여 나온 윤곽 → 볼록하게
    occ = ndimage.gaussian_filter(occ.astype(float), 2.0) > 0.5                                         # 바닥 윤곽을 매끈하게
    idx = ndimage.distance_transform_edt(~np.isfinite(G), return_distances=False, return_indices=True); Gf = G[tuple(idx)]; Gf[~occ] = 0      # 빈 칸은 가까운 칸 값으로
    Gs = ndimage.gaussian_filter(Gf, 1.6); w = ndimage.gaussian_filter(occ.astype(float), 1.6); Gs = np.where(occ, Gs / np.maximum(w, 1e-3), 0); Gs = np.clip(Gs, 0, None)   # 홀드 안에서만 매끈하게
    save[f"g{i}"] = Gs.astype(np.float32); save[f"o{i}"] = o; save[f"f{i}"] = f; save[f"k{i}"] = int(k0) + i; save[f"p{i}"] = q.astype(np.float32); save[f"c{i}"] = C[s][lab == k]      # p·c: 이 홀드의 점과 색
    print(f"홀드 {int(k0) + i}: 점 {len(q)}, 면 {f} (발이 그 면에 {sc:.0%}), 가운데 uv {ft.mean(0).round(1)}, 바닥 {np.ptp(ft[:, 0]):.0f}x{np.ptp(ft[:, 1]):.0f}cm, 면에서 높이 최고 {Gs.max():.1f}cm, 색 {C[s][lab == k].mean(0).round(0)}"); i += 1
save["nb"] = i
Ub, Cb = U[res < 0.6], C[res < 0.6]                                                           # 면·벽의 색 표본: 홀드가 아닌 점만, 0.4cm 칸마다 한 점
v = np.round(Ub / 0.4).astype(int); _, first = np.unique(v, axis=0, return_index=True); save["cu"] = Ub[first].astype(np.float32); save["cc"] = Cb[first]
np.savez_compressed(out_, **save); print("저장", out_, "홀드", i, "색 표본", len(first))
