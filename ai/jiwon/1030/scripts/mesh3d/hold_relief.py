"""복원한 점구름(COLMAP dense / VGGT)에서 라벨된 홀드 영역만 잘라 '벽에서 튀어나온 높이'를 본다.

- 기준 사진(라벨 JSON의 사진) 카메라로 점을 투영해 홀드 다각형 안의 점만 고른다.
- 벽 평면은 홀드마다 다각형 바깥 띠(ring)의 점으로 따로 맞춘다 (벽이 꺾여 있어도 됨).
- 높이는 홀드 긴 변(L, 벽 평면 위 길이) 대비 % → 3D 겨냥도의 높이 %와 같은 단위.
결과: <out>/relief_<hold>.png (사진 | COLMAP | VGGT 높이맵 + 옆모습), relief_summary.json
"""
import argparse, json, os
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
                     [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
                     [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]])


def load_colmap(txt_dir, ply, ref):
    import open3d as o3d
    cams = {}
    for ln in open(os.path.join(txt_dir, "cameras.txt")):
        if ln.startswith("#") or not ln.strip(): continue
        t = ln.split(); cams[t[0]] = (t[1], int(t[2]), int(t[3]), np.array(t[4:], float))
    lines = [l for l in open(os.path.join(txt_dir, "images.txt")) if not l.startswith("#")]
    for l in lines[::2]:
        t = l.split()
        if t[-1] == ref:
            R, tv, cam = qvec2rot(np.array(t[1:5], float)), np.array(t[5:8], float), cams[t[8]]
    model, W, H, p = cam
    assert model == "OPENCV", model
    fx, fy, cx, cy, k1, k2, p1, p2 = p

    def project(X):
        Xc = X @ R.T + tv
        x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
        r2 = x*x + y*y; rad = 1 + k1*r2 + k2*r2*r2
        xd = x*rad + 2*p1*x*y + p2*(r2 + 2*x*x); yd = y*rad + p1*(r2 + 2*y*y) + 2*p2*x*y
        return np.stack([fx*xd + cx, fy*yd + cy], 1), Xc[:, 2]
    pc = o3d.io.read_point_cloud(ply)
    return np.asarray(pc.points), (np.asarray(pc.colors) * 255).astype(np.uint8), project, (W, H), -R.T @ tv


def load_vggt(npz, conf_pct, ref_only):
    d = np.load(npz)
    sl = slice(0, 1) if ref_only else slice(None)   # 여러 장을 합치면 장마다 깊이가 조금씩 어긋나 겹층이 생김
    P, Q, C = d["points"][sl].reshape(-1, 3), d["conf"][sl].reshape(-1), d["colors"][sl].reshape(-1, 3)
    keep = Q > np.percentile(Q, conf_pct)
    E, K = d["extrinsic"][0], d["intrinsic"][0]
    H, W = d["size"]
    sx, sy = W / 4000, H / 3000            # crop 모드: 가로 518로 줄이고 세로는 14배수로 반올림

    def project(X):
        Xc = X @ E[:, :3].T + E[:, 3]
        uv = (Xc[:, :2] / Xc[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        return uv / [sx, sy], Xc[:, 2]       # 원본 4000x3000 픽셀 좌표로 돌려준다
    return P[keep], C[keep], project, (4000, 3000), -E[:, :3].T @ E[:, 3]


def fit_plane(X):
    c = X.mean(0); _, _, vt = np.linalg.svd(X - c, full_matrices=False)
    return c, vt[2]


def robust_plane(X, it=200, thr=None, rng=np.random.default_rng(0)):
    if thr is None:
        thr = 0.02 * np.linalg.norm(X.max(0) - X.min(0))
    best = None
    for _ in range(it):
        s = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-12: continue
        n /= nn; inl = np.abs((X - s[0]) @ n) < thr
        if best is None or inl.sum() > best.sum(): best = inl
    return fit_plane(X[best])


def hold_points(src, poly, cam_pos):
    P, C, project, (W, H), _ = src
    uv, z = project(P)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
    P, C, uv = P[ok], C[ok], uv[ok]
    x0, y0 = poly.min(0); x1, y1 = poly.max(0); L = max(x1 - x0, y1 - y0)
    pad = int(0.6 * L)
    box = (uv[:, 0] > x0 - pad) & (uv[:, 0] < x1 + pad) & (uv[:, 1] > y0 - pad) & (uv[:, 1] < y1 + pad)
    P, C, uv = P[box], C[box], uv[box]
    # 다각형 마스크 (원본 좌표계 그대로, 바운딩박스 기준 로컬)
    ox, oy = int(x0 - pad), int(y0 - pad); w, h = int(x1 - x0 + 2*pad), int(y1 - y0 + 2*pad)
    m_in = np.zeros((h, w), np.uint8); cv2.fillPoly(m_in, [np.round(poly - [ox, oy]).astype(np.int32)], 1)
    ring = cv2.dilate(m_in, np.ones((int(0.45*L) | 1,) * 2, np.uint8)) - cv2.dilate(m_in, np.ones((int(0.12*L) | 1,) * 2, np.uint8))
    inn = cv2.dilate(m_in, np.ones((5, 5), np.uint8))
    ij = np.clip(np.round(uv - [ox, oy]).astype(int), 0, [w - 1, h - 1])
    is_in, is_ring = inn[ij[:, 1], ij[:, 0]] > 0, ring[ij[:, 1], ij[:, 0]] > 0
    if is_ring.sum() < 30 or is_in.sum() < 30:
        return None
    c, n = robust_plane(P[is_ring])
    if (cam_pos - c) @ n < 0: n = -n            # 법선을 카메라(=벽 바깥) 쪽으로
    hgt = (P - c) @ n
    # 벽 평면 위 2축 (u: 사진 가로 방향에 가깝게)
    u_ax = np.cross(n, [0, 1, 0]) if abs(n[1]) < 0.9 else np.cross(n, [1, 0, 0]); u_ax /= np.linalg.norm(u_ax)
    v_ax = np.cross(n, u_ax)
    Pin = P[is_in]; uu, vv = (Pin - c) @ u_ax, (Pin - c) @ v_ax
    Lw = max(np.ptp(uu), np.ptp(vv))                # 홀드 긴 변 (월드 단위)
    hin = hgt[is_in] / Lw * 100
    # 벽 뒤로 빠진 엉뚱한 점(배경) 제거
    sel = (hin > -40) & (hin < 150)
    return dict(uv=uv[is_in][sel], h=hin[sel], uu=uu[sel] / Lw, vv=vv[sel] / Lw, col=C[is_in][sel],
                ring_rms=float(np.sqrt(np.mean(((P[is_ring] - c) @ n) ** 2)) / Lw * 100),
                n=int(sel.sum()), box=(ox, oy, w, h))


def relief_img(r, box, cell):
    ox, oy, w, h = box
    gw, gh = w // cell + 1, h // cell + 1
    g = np.full((gh, gw), np.nan)
    ij = ((r["uv"] - [ox, oy]) // cell).astype(int)
    for (i, j), v in zip(ij, r["h"]):
        if 0 <= i < gw and 0 <= j < gh and not (g[j, i] >= v): g[j, i] = v
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--colmap-txt"); ap.add_argument("--colmap-ply")
    ap.add_argument("--vggt-npz"); ap.add_argument("--vggt-conf", type=float, default=40)
    ap.add_argument("--vggt-all-frames", action="store_true", help="기본은 기준 사진 깊이만 사용")
    ap.add_argument("--exclude", default="5")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ref = os.path.basename(a.image)
    srcs = {}
    if a.colmap_ply: srcs["COLMAP"] = load_colmap(a.colmap_txt, a.colmap_ply, ref)
    if a.vggt_npz: srcs["VGGT"] = load_vggt(a.vggt_npz, a.vggt_conf, not a.vggt_all_frames)
    for k, s in srcs.items(): print(k, "points", len(s[0]))

    d = json.load(open(a.json, encoding="utf-8"))
    photo = np.asarray(Image.open(a.image).convert("RGB"))   # cv2.imread는 한글 경로를 못 읽음
    excl = {int(x) for x in a.exclude.split(",") if x}
    os.makedirs(a.out, exist_ok=True)
    summary = []
    for ann in d["annotations"]:
        hid = ann["id"]
        if hid in excl or ann["category_id"] != 1: continue
        poly = np.array(ann["segmentation"][0], float).reshape(-1, 2)
        res = {k: hold_points(s, poly, s[4]) for k, s in srcs.items()}
        any_r = next((r for r in res.values() if r), None)
        if any_r is None:
            print(hid, "점 부족"); continue
        ox, oy, w, h = any_r["box"]
        fig, ax = plt.subplots(2, 1 + len(srcs), figsize=(4.2 * (1 + len(srcs)), 7.6))
        crop = photo[max(oy, 0):oy + h, max(ox, 0):ox + w]
        loop = np.vstack([poly, poly[:1]]) - [max(ox, 0), max(oy, 0)]
        ax[0, 0].imshow(crop); ax[0, 0].plot(loop[:, 0], loop[:, 1], "y-", lw=1)
        ax[0, 0].set_title(f"#{hid} {ann['attributes']['hold_type']}"); ax[0, 0].axis("off"); ax[1, 0].axis("off")
        row = dict(id=hid, type=ann["attributes"]["hold_type"])
        for k, (name, r) in enumerate(res.items(), 1):
            if r is None:
                ax[0, k].set_title(f"{name}: 점 부족"); ax[0, k].axis("off"); ax[1, k].axis("off"); continue
            cell = max(4, int(max(w, h) / 90))
            g = relief_img(r, (ox, oy, w, h), cell)
            im = ax[0, k].imshow(g, cmap="turbo", vmin=-5, vmax=max(20, np.nanpercentile(r["h"], 98)))
            ax[0, k].set_title(f"{name} 높이(긴변 %) · 점 {r['n']}"); ax[0, k].axis("off"); fig.colorbar(im, ax=ax[0, k], fraction=.04)
            ax[1, k].scatter(r["uu"], r["h"] / 100, c=r["col"] / 255, s=2)
            ax[1, k].axhline(0, color="k", lw=.8); ax[1, k].set_aspect("equal")
            ax[1, k].set_title("옆모습 (가로축=벽 위치, 세로=높이)"); ax[1, k].set_xlabel("긴 변 대비")
            hp = np.percentile(r["h"], [50, 95])
            row[name] = dict(points=r["n"], h_median=round(float(hp[0]), 1), h_p95=round(float(hp[1]), 1),
                             wall_noise=round(r["ring_rms"], 1))
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"relief_{hid:02d}.png"), dpi=80); plt.close(fig)
        summary.append(row); print(row)
    json.dump(summary, open(os.path.join(a.out, "relief_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
