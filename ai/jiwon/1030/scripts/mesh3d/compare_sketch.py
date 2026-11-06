"""사람이 그린 3D 겨냥도(결과 저장 JSON)와 사진 복원 높이(VGGT/COLMAP)를 홀드별로 비교한다.

둘 다 기준 사진 픽셀 격자 위 '벽에서의 높이(홀드 긴 변 %)'로 바꿔서 같은 칸끼리 비교한다.
- 겨냥도: 면마다 삼각형으로 나눠 높이를 보간, 칸마다 가장 높은 면 값.
- 복원: hold_relief.hold_points 결과를 같은 칸에 최대값으로 모음.
결과: <out>/cmp_<hold>.png, cmp_summary.json, cmp_all.png
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from hold_relief import load_colmap, load_vggt, hold_points

plt.rcParams["font.family"] = "Malgun Gothic"


def sketch_grid(h, box, cell):
    ox, oy, w, ht = box
    gw, gh = w // cell + 1, ht // cell + 1
    g = np.full((gh, gw), np.nan)
    V = {v["id"]: (np.array(v["image"], float), v["z_rel"] * 100) for v in h["vertices"]}
    jj, ii = np.mgrid[0:gh, 0:gw]
    P = np.stack([ox + (ii + .5) * cell, oy + (jj + .5) * cell], -1)
    for f in h["faces"]:
        ids = [i for i in f["vertex_ids"] if i in V]
        for k in range(1, len(ids) - 1):              # 부채꼴 삼각형
            (a, za), (b, zb), (c, zc) = V[ids[0]], V[ids[k]], V[ids[k + 1]]
            T = np.array([b - a, c - a]).T
            if abs(np.linalg.det(T)) < 1e-6: continue
            l = np.einsum("ij,hwj->hwi", np.linalg.inv(T), P - a)
            inside = (l[..., 0] >= 0) & (l[..., 1] >= 0) & (l.sum(-1) <= 1)
            z = za + l[..., 0] * (zb - za) + l[..., 1] * (zc - za)
            g = np.where(inside & ~(g >= z), z, g)
    return g


def meas_grid(r, box, cell):
    ox, oy, w, ht = box
    g = np.full((ht // cell + 1, w // cell + 1), np.nan)
    ij = ((r["uv"] - [ox, oy]) // cell).astype(int)
    for (i, j), v in zip(ij, r["h"]):
        if 0 <= i < g.shape[1] and 0 <= j < g.shape[0] and not (g[j, i] >= v): g[j, i] = v
    return g


ap = argparse.ArgumentParser()
ap.add_argument("--sketch", required=True, help="3D겨냥도 '결과 저장 (JSON)' 파일")
ap.add_argument("--json", required=True); ap.add_argument("--image", required=True)
ap.add_argument("--colmap-txt"); ap.add_argument("--colmap-ply"); ap.add_argument("--vggt-npz")
ap.add_argument("--out", required=True)
a = ap.parse_args()

S = json.load(open(a.sketch, encoding="utf-8"))
anns = {x["id"]: x for x in json.load(open(a.json, encoding="utf-8"))["annotations"]}
srcs = {}
if a.vggt_npz: srcs["VGGT"] = load_vggt(a.vggt_npz, 20, True)
if a.colmap_ply: srcs["COLMAP"] = load_colmap(a.colmap_txt, a.colmap_ply, os.path.basename(a.image))
photo = np.asarray(Image.open(a.image).convert("RGB"))
os.makedirs(a.out, exist_ok=True)
rows = []
for h in S["holds"]:
    if not h["faces"]: continue
    poly = np.array(anns[h["id"]]["segmentation"][0], float).reshape(-1, 2)
    res = {k: hold_points(s, poly, s[4]) for k, s in srcs.items()}
    r0 = next((r for r in res.values() if r), None)
    if r0 is None: continue
    ox, oy, w, ht = box = r0["box"]
    cell = max(4, int(max(w, ht) / 70))
    gs = sketch_grid(h, box, cell)
    row = dict(id=h["id"], type=h["hold_type"], sketch_max=round(float(np.nanmax(gs)), 1),
               sketch_mean=round(float(np.nanmean(gs)), 1))
    fig, ax = plt.subplots(1, 2 + 2 * len(srcs), figsize=(3.6 * (2 + 2 * len(srcs)), 3.8))
    crop = photo[max(oy, 0):oy + ht, max(ox, 0):ox + w]
    ax[0].imshow(crop); ax[0].set_title(f"#{h['id']} {h['hold_type']}"); ax[0].axis("off")
    vmax = max(20, row["sketch_max"])
    ax[1].imshow(gs, cmap="turbo", vmin=-5, vmax=vmax); ax[1].set_title(f"겨냥도 (최고 {row['sketch_max']}%)"); ax[1].axis("off")
    for k, (name, r) in enumerate(res.items()):
        A, B = ax[2 + 2 * k], ax[3 + 2 * k]
        if r is None:
            A.set_title(f"{name}: 점 부족"); A.axis("off"); B.axis("off"); continue
        gm = meas_grid(r, box, cell)
        both = ~np.isnan(gs) & ~np.isnan(gm)
        A.imshow(gm, cmap="turbo", vmin=-5, vmax=vmax); A.axis("off")
        if both.sum() >= 10:
            x, y = gs[both], gm[both]
            corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
            hi = x > 0.5 * x.max()
            ratio = float(np.median(y[hi]) / np.median(x[hi])) if hi.any() and np.median(x[hi]) > 0 else float("nan")
            row[name] = dict(max=round(float(np.nanpercentile(gm, 95)), 1), corr=round(corr, 2), ratio=round(ratio, 2), cells=int(both.sum()))
            B.scatter(x, y, s=4, alpha=.5); lim = [-5, vmax]; B.plot(lim, lim, "k--", lw=.8)
            B.set_xlim(lim); B.set_ylim(-10, vmax); B.set_xlabel("겨냥도 높이 %"); B.set_ylabel(f"{name} 높이 %")
            B.set_title(f"상관 {corr:.2f} · 비율 {ratio:.2f}")
        A.set_title(f"{name} (p95 {np.nanpercentile(gm, 95):.1f}%)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"cmp_{h['id']:02d}.png"), dpi=75); plt.close(fig)
    rows.append(row); print(row)
json.dump(rows, open(os.path.join(a.out, "cmp_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
ims = [Image.open(os.path.join(a.out, f"cmp_{r['id']:02d}.png")) for r in rows]
if ims:
    W = max(i.width for i in ims); sheet = Image.new("RGB", (W, sum(i.height for i in ims)), "white"); y = 0
    for i in ims: sheet.paste(i, (0, y)); y += i.height
    sheet.save(os.path.join(a.out, "cmp_all.png"))
