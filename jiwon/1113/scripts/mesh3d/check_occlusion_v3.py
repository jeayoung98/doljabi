"""겹친 홀드를 자른 결과를 눈으로 확인: 묶음마다 [같이 본 모습] [홀드를 하나씩 떼어 정면에서 본 모습 — 다른 홀드가 덮은 자리가 구멍으로 보여야 함]"""
import json, sys, numpy as np, cv2, trimesh
D = "out/mesh3d/bkred_1102/final_wall4_v3/"; W = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8")); H = {h["hold_id"]: h for h in W["holds"]}; byname = {(h["source_id"] or h["hold_id"]): h for h in W["holds"]}
def load(h): m = trimesh.load(D + h["file"], process=False); return np.asarray(m.vertices), np.asarray(m.faces), np.asarray(m.visual.vertex_colors[0][:3], float)
def render(meshes, d, up, SZ=380, bg=246):
    d = d / np.linalg.norm(d); x = np.cross(up, d); x /= np.linalg.norm(x); y = np.cross(d, x); allV = np.concatenate([m[0] for m in meshes]); c = allV.mean(0); P = lambda V: np.stack([(V - c) @ x, (V - c) @ y, (V - c) @ d], 1); A = P(allV); lo, hi = A[:, :2].min(0) - 3, A[:, :2].max(0) + 3; s = SZ / max(hi - lo)
    img = np.full((int((hi[1] - lo[1]) * s), int((hi[0] - lo[0]) * s), 3), bg, np.uint8); tris = []; L = d + 0.35 * y - 0.25 * x; L /= np.linalg.norm(L)
    for V, F, col in meshes:
        X = P(V); px = np.stack([(X[:, 0] - lo[0]) * s, (hi[1] - X[:, 1]) * s], 1); t = V[F]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; sh = 0.45 + 0.55 * np.abs(n @ L)
        tris.append((X[F].mean(1)[:, 2], px[F], np.clip(np.outer(sh, np.maximum(col, 60))[:, ::-1], 0, 255)))
    z = np.concatenate([t[0] for t in tris]); pp = np.concatenate([t[1] for t in tris]); cc = np.concatenate([t[2] for t in tris])
    for i in np.argsort(z): cv2.fillConvexPoly(img, pp[i].round().astype(np.int32), tuple(int(v) for v in cc[i]))
    return img
def pad(im, h): return np.concatenate([im, np.full((h - im.shape[0], im.shape[1], 3), 246, np.uint8)], 0) if im.shape[0] < h else im[:h]
rows = []
for grp in sys.argv[2:]:
    hs = [byname[n] for n in grp.split(",")]; ms = [load(h) for h in hs]; wn = np.array(hs[0]["wall_normal"]); up = np.array([0, 1.0, 0]); tiles = [render(ms, wn, up), render(ms, wn + 0.9 * np.cross(up, wn), up)]
    for h, m in zip(hs, ms):
        t = render([m], wn, up, SZ=260); cv2.putText(t, "%s in-other %d%%" % (h["source_id"] or h["hold_id"], round(100 * h["cut_inside_other_ratio"])), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1); tiles.append(t)
    hh = max(t.shape[0] for t in tiles); rows.append(np.concatenate([pad(t, hh) for t in tiles], 1))
ww = max(r.shape[1] for r in rows); out = np.concatenate([np.concatenate([r, np.full((r.shape[0], ww - r.shape[1], 3), 246, np.uint8)], 1) for r in rows], 0); cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(sys.argv[1]); print(out.shape)
