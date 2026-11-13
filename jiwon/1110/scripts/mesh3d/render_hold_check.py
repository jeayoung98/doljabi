"""홀드 메시 비교 그림: 홀드마다 [이전 | 지금] 비스듬한 시점 렌더 (주변 벽 포함).
사용: python render_hold_check.py <이전 final> <지금 final> <출력.png> [문제ID]   (문제ID 없으면 모든 target 홀드)
"""
import json, sys, numpy as np, open3d as o3d, trimesh, cv2

A, Bd, OUT = sys.argv[1:4]; PID = sys.argv[4] if len(sys.argv) > 4 else None
TW, TH, PAD = 360, 300, 6


def load(d):
    m = trimesh.load(d + "/wall_cm_full.ply", process=False); lab = np.load(d + "/face_hold_label.npy")
    H = {h["hold_id"]: h for h in json.load(open(d + "/sim_export/holds_wall_cm.json", encoding="utf-8"))["holds"]}
    return m, lab, H


def crop(m, lab, h, margin=5):
    lo = np.array(h["bbox_min_cm"]) - margin; hi = np.array(h["bbox_max_cm"]) + margin
    c = m.vertices[m.faces].mean(1); s = ((c[:, :2] >= lo[:2]) & (c[:, :2] <= hi[:2])).all(1)
    return trimesh.Trimesh(m.vertices, m.faces[s], process=False), lab[s]


def shot(t, fl, h):
    """점 찍기 z-버퍼 렌더 (면 법선 음영). 벽 회색, 홀드 연한 주황"""
    X, fi = trimesh.sample.sample_surface(t, 900_000, seed=0); N = t.face_normals[fi]
    c = (np.array(h["bbox_min_cm"]) + np.array(h["bbox_max_cm"])) / 2; n = np.array(h["wall_normal"]); size = max(h["width_cm"], h["height_cm"], 8) + 10
    d = n + 0.75 * np.array([1, 0, 0]) + 0.45 * np.array([0, 1, 0]); d /= np.linalg.norm(d)
    rgt = np.cross([0, 1, 0], d); rgt /= np.linalg.norm(rgt); up = np.cross(d, rgt)
    Y = X - c; u = Y @ rgt; v = Y @ up; z = Y @ d
    sc = min(TW, TH) / size; px = (TW / 2 + u * sc).astype(int); py = (TH / 2 - v * sc).astype(int)
    ok = (px >= 0) & (px < TW) & (py >= 0) & (py < TH); px, py, z, N, fi = px[ok], py[ok], z[ok], N[ok], fi[ok]
    L = np.array([-0.35, 0.55, 0.75]) @ np.stack([rgt, up, d]); L /= np.linalg.norm(L)
    sh = np.clip(np.abs(N @ L), 0, 1) * 0.8 + 0.2
    base = np.where((fl[fi] > 0)[:, None], [0.55, 0.7, 1.0], [0.8, 0.8, 0.8])          # BGR
    o = np.argsort(z); px, py, sh, base = px[o], py[o], sh[o], base[o]               # 가까운 점이 마지막에 덮음
    im = np.full((TH, TW, 3), 255, np.float32); im[py, px] = base * sh[:, None] * 255
    return im.astype(np.uint8)


ma, la, Ha = load(A); mb, lb, Hb = load(Bd)
pj = json.load(open(Bd + "/sim_export/problems.json", encoding="utf-8"))["problems"]
ids = []
for p in pj:
    if PID and p["problem_id"] != PID: continue
    ids += [(p["problem_id"], i) for i in p["target_hold_ids"]]
tiles = []
for pid, i in ids:
    hb = Hb[i]; row = []
    ha = next((x for x in Ha.values() if x["source_id"] and x["source_id"] == hb["source_id"]), None) or \
        min(Ha.values(), key=lambda x: np.linalg.norm(np.array(x["center_cm"]) - hb["center_cm"]))
    for m, h, tag in ((ma, ha, "before " + ha["hold_id"]), (mb, hb, "now " + i)):
        im = shot(*crop(m, la if m is ma else lb, hb), hb)            # 같은 범위·시점으로
        cv2.putText(im, f"{tag} {hb['source_id'] or ''} {pid[-2:]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2)
        row.append(im)
    tiles.append(np.hstack([row[0], np.full((TH, PAD, 3), 255, np.uint8), row[1]]))
per = 2; rows = []
for k in range(0, len(tiles), per):
    t = tiles[k:k + per] + [np.full_like(tiles[0], 255)] * (per - len(tiles[k:k + per]))
    rows.append(np.hstack([np.hstack([x, np.full((TH, 20, 3), 200, np.uint8)]) for x in t]))
cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(OUT); print("저장", OUT, len(ids), "홀드")
