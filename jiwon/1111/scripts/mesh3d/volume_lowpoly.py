"""볼륨(평평한 판 몇 장으로 된 큰 덩어리)을 적은 삼각형의 각진 입체로 다시 만든다. outline_holds_mesh.py 다음에 실행.
- 어떤 볼륨을: out/mesh3d/bkred_1102/volume_overrides.json  [{"source_id": "R4"} 또는 {"pt_cm": [x, y]}, ...]
- 방법:
  1) 그린 외곽선 → 꼭짓점 몇 개로 단순화 → 벽면 위로 올림. 볼륨이 붙은 벽판 평면 = 외곽선 바깥 2~8cm 벽 점으로 맞춤 (기운 판이어도 그 판 기준)
  2) 그 판 기준 높이 = 원본 점(판 법선 방향). 위에 붙은 다른 홀드 자리는 빼고 메움
  3) 판(평면)을 RANSAC 으로 하나씩 찾음 (최대 MAXPL 장)
  4) 볼록한 입체 = 벽판 위 ∩ 모든 판 아래 ∩ 외곽선 기둥 안 → 모서리 날카롭고 삼각형 수십 개. 위에 붙은 홀드는 볼륨 표면 아래로 들어간 부분을 표면으로 올림
  5) 볼륨 안에 거의 다 들어간, 문제 소속 없는 같은 색 자동 조각은 볼륨에 합침(삭제)
- parts/, wall_cm_full.ply, face_hold_label.npy, holds_wall_cm.json, problems/*.json 을 다시 씀
사용: python volume_lowpoly.py [--preview out.jpg]
"""
import json, os, sys, numpy as np, open3d as o3d, trimesh, cv2
from scipy.spatial import Delaunay, cKDTree
from scipy.ndimage import gaussian_filter, median_filter
from scipy.interpolate import LinearNDInterpolator
from matplotlib.path import Path as MPath

B = "out/mesh3d/bkred_1102/"; D = os.environ.get("BKRED_OUT", B + "final/"); CFG = B + "volume_overrides.json"
SIMP, MAXPL, PL_TOL, MINFR = 1.2, 6, 0.8, 0.06       # 외곽선 단순화 cm / 판 최대 장수 / 판에 속하는 점 거리 cm / 판 하나 최소 점 비율
PREVIEW = sys.argv[sys.argv.index("--preview") + 1] if "--preview" in sys.argv else None
if not os.path.exists(CFG): print("볼륨 설정 없음:", CFG); sys.exit(0)
CF = json.load(open(CFG, encoding="utf-8"))

fr = json.load(open(D + "frame.json", encoding="utf-8")); R = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
pc = o3d.io.read_point_cloud(B + "merged_photo_video.ply")
P = (np.asarray(pc.points) - fr["plane_point_world"]) @ R.T * fr["cm_per_unit"] - fr["origin_offset_cm"]; Cp = np.asarray(pc.colors)
kP2 = cKDTree(P[:, :2])
J = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8")); H = J["holds"]
wm = o3d.io.read_triangle_mesh(D + "parts/wall.ply"); Vw = np.asarray(wm.vertices); ZW = LinearNDInterpolator(Vw[:, :2], Vw[:, 2])
polys_of = lambda h: h.get("outline_cm") or h.get("outline_cm_auto") or []


def find(c):
    if c.get("source_id"): return next((h for h in H if h["source_id"] == c["source_id"]), None)
    pt = c["pt_cm"]; best = None; ba = 1e18
    for h in H:
        for pl in polys_of(h):
            if MPath(np.array(pl)).contains_point(pt):
                a = abs(cv2.contourArea(np.array(pl, np.float32)))
                if a < ba: best, ba = h, a
    return best


def plane_fit(X):
    m = X.mean(0); n = np.linalg.svd(X - m)[2][2]; return m, (n if n[2] > 0 else -n)


def build_volume(h, cfg):
    poly = np.array(max(polys_of(h), key=lambda p: abs(cv2.contourArea(np.array(p, np.float32)))), float)
    sp = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), SIMP, True)[:, 0].astype(float)
    Pp = MPath(poly); lo, hi = poly.min(0) - 10, poly.max(0) + 10
    ids = np.array(kP2.query_ball_point((lo + hi) / 2, np.linalg.norm(hi - lo) / 2))
    Q = P[ids]; Qc = Cp[ids]
    # 벽판 평면: 외곽선 바깥 2~8cm 의 벽 점 (벽 메시 높이에 가까운 점만)
    inside = Pp.contains_points(Q[:, :2])
    pa, pb = poly, np.roll(poly, -1, 0); pab = pb - pa                      # 외곽선(선분)까지 거리
    tt = np.clip(((Q[:, None, :2] - pa[None]) * pab[None]).sum(2) / ((pab * pab).sum(1)[None] + 1e-12), 0, 1)
    d_out = np.linalg.norm(pa[None] + tt[..., None] * pab[None] - Q[:, None, :2], axis=2).min(1)
    zw = ZW(Q[:, :2]); ring = ~inside & (d_out > 2) & (d_out < 8) & np.isfinite(zw) & (np.abs(Q[:, 2] - zw) < 2)
    m, n = (np.array(h["wall_point_cm"]), np.array(h["wall_normal"]))
    if ring.sum() > 200:                                            # 바깥 고리에서 가장 큰 평면 하나 (모서리 옆이면 다른 판이 섞이므로 RANSAC)
        r_ = Q[ring]; rg = np.random.default_rng(1); bi = (0, None)
        for _ in range(1500):
            q = r_[rg.choice(len(r_), 3, replace=False)]; nn = np.cross(q[1] - q[0], q[2] - q[0])
            if np.linalg.norm(nn) < 1e-6: continue
            nn /= np.linalg.norm(nn); inl = np.abs((r_ - q[0]) @ nn) < 0.6
            if inl.sum() > bi[0]: bi = (inl.sum(), inl)
        m, n = plane_fit(r_[bi[1]])
    a1 = np.cross([0, 1, 0], n); a1 /= np.linalg.norm(a1); a2 = np.cross(n, a1)
    lift = lambda xy: np.column_stack([xy, m[2] - (n[0] * (xy[:, 0] - m[0]) + n[1] * (xy[:, 1] - m[1])) / n[2]])   # 정면 xy → 판 위 점
    to_l = lambda X: np.stack([(X - m) @ a1, (X - m) @ a2], 1)
    B3 = lift(sp); Bl = to_l(B3)                                      # 단순화한 외곽선 꼭짓점 (판 위)
    # 판 기준 높이 (위에 붙은 다른 홀드 자리 제외)
    others = [np.array(pl) for o in H if o is not h and o.get("problem_ids") or o is not h and o.get("source_id") for pl in polys_of(o)
              if MPath(poly).contains_points(np.array(pl)).mean() > 0.5]
    occl = np.zeros(len(Q), bool)
    for pl in others: occl |= MPath(pl).contains_points(Q[:, :2])
    hv = (Q - m) @ n; sel = inside & ~occl & (hv > -2) & (hv < 60)
    L = to_l(Q[sel]); Hs = hv[sel]; Cs = Qc[sel]
    if cfg.get("layout"):                                           # 사람이 그려 준 면 구조대로
        selw = (inside | (d_out < 8)) & ~occl & (hv > -2) & (hv < 60) & (inside | (np.abs(hv) < 1.5))   # 외곽선 밖은 이 벽판 높이인 점만
        return build_layout(h, cfg, dict(m=m, n=n, a1=a1, a2=a2, poly=poly, L=L, Hs=Hs, Cs=Cs, others=others, lift=lift, to_l=to_l,
                                         Lw=to_l(Q[selw]), Hw=hv[selw]))
    # 3) 판(평면) 찾기: RANSAC 으로 윗면 평면을 하나씩 (h = a·u + b·v + c)
    Xl = np.column_stack([L, Hs]); Xl = Xl[Hs > 0.8]; rng = np.random.default_rng(0); planes = []; rem = Xl.copy()
    NPL = int(cfg.get("n_faces", 0)) or MAXPL; minfr = 0.015 if cfg.get("n_faces") else MINFR
    for _ in range(NPL):
        if len(rem) < 200: break
        best = (0, None)
        for _ in range(1500):
            q = rem[rng.choice(len(rem), 3, replace=False)]; A_ = np.column_stack([q[:, :2], np.ones(3)])
            if abs(np.linalg.det(A_)) < 1e-6: continue
            co = np.linalg.solve(A_, q[:, 2])
            if np.hypot(co[0], co[1]) > 3: continue                     # 벽판에서 70도 넘게 선 면은 판이 아님
            inl = np.abs(rem[:, 0] * co[0] + rem[:, 1] * co[1] + co[2] - rem[:, 2]) < PL_TOL
            if inl.sum() > best[0]: best = (inl.sum(), inl)
        if best[0] < max(40, minfr * len(Xl)): break
        q = rem[best[1]]; co = np.linalg.lstsq(np.column_stack([q[:, :2], np.ones(len(q))]), q[:, 2], rcond=None)[0]
        inl = np.abs(rem[:, 0] * co[0] + rem[:, 1] * co[1] + co[2] - rem[:, 2]) < PL_TOL
        planes.append(co); rem = rem[~inl]
    def fit(q): return np.linalg.lstsq(np.column_stack([q[:, :2], np.ones(len(q))]), q[:, 2], rcond=None)[0]
    def ang(p, q): n1 = np.array([-p[0], -p[1], 1]); n2 = np.array([-q[0], -q[1], 1]); return np.degrees(np.arccos(abs(n1 @ n2) / np.linalg.norm(n1) / np.linalg.norm(n2)))
    tries = 0
    while cfg.get("n_faces") and len(planes) < NPL and tries < 6:   # 판이 모자라면: 점이 가장 많은 판을 둘로 나눠 봄 (거의 같은 기울기로 이어진 두 면)
        tries += 1; Hp = np.stack([Xl[:, 0] * a + Xl[:, 1] * b + c for a, b, c in planes]); act = Hp.argmin(0)
        order = np.argsort(-np.bincount(act, minlength=len(planes))); done = False
        for i in order:
            q = Xl[act == i]; best = (0, None)
            for _ in range(1500):
                t = q[rng.choice(len(q), 3, replace=False)]; A_ = np.column_stack([t[:, :2], np.ones(3)])
                if abs(np.linalg.det(A_)) < 1e-6: continue
                co = np.linalg.solve(A_, t[:, 2]); inl = np.abs(q[:, 0] * co[0] + q[:, 1] * co[1] + co[2] - q[:, 2]) < 0.35
                if inl.sum() > best[0]: best = (inl.sum(), inl)
            if best[1] is None or not (0.15 < best[0] / len(q) < 0.85): continue
            p1, p2 = fit(q[best[1]]), fit(q[~best[1]])
            if ang(p1, p2) < 3: continue
            planes[i] = p1; planes.append(p2); done = True; print(f"    판 나눔: {len(q)}점 → {best[0]} + {len(q) - best[0]} (각 {ang(p1, p2):.0f}도)"); break
        if not done: break
        for _ in range(10):
            Hp = np.stack([Xl[:, 0] * a + Xl[:, 1] * b + c for a, b, c in planes]); act = Hp.argmin(0)
            planes = [fit(Xl[(act == k) & (np.abs(Hp[k] - Xl[:, 2]) < 1.5)]) if ((act == k) & (np.abs(Hp[k] - Xl[:, 2]) < 1.5)).sum() > 25 else planes[k] for k in range(len(planes))]
    for _ in range(15):                                             # 다듬기: 점마다 '가장 낮은 판'(볼록 입체의 윗면)에 배정 → 판 다시 맞춤
        Hp = np.stack([Xl[:, 0] * a + Xl[:, 1] * b + c for a, b, c in planes]); act = Hp.argmin(0); new = []
        for i, co in enumerate(planes):
            q = Xl[(act == i) & (np.abs(Hp[i] - Xl[:, 2]) < 1.5)]
            new.append(np.linalg.lstsq(np.column_stack([q[:, :2], np.ones(len(q))]), q[:, 2], rcond=None)[0] if len(q) > 25 else None)
        planes = [c for c in new if c is not None]
    Hp = np.stack([Xl[:, 0] * a + Xl[:, 1] * b + c for a, b, c in planes]); act = Hp.argmin(0)
    print("    판별 점 수", np.bincount(act, minlength=len(planes)).tolist(), "/ 전체", len(Xl),
          "/ 기울기(도)", [round(float(np.degrees(np.arctan(np.hypot(a, b)))), 0) for a, b, c in planes])
    # 4) 볼록한 입체 = 벽판 위(h≥0) ∩ 모든 판 아래 ∩ 외곽선 기둥 안
    from scipy.spatial import HalfspaceIntersection, ConvexHull
    hull2 = cv2.convexHull(Bl.astype(np.float32))[:, 0].astype(float)
    if cv2.contourArea(hull2.astype(np.float32)) < 0: hull2 = hull2[::-1]
    HS = [[-a, -b, 1.0, -c] for a, b, c in planes] + [[0, 0, -1.0, 0]]
    for k in range(len(hull2)):
        p0, p1 = hull2[k], hull2[(k + 1) % len(hull2)]; e = p1 - p0; HS.append([e[1], -e[0], 0.0, e[0] * p0[1] - e[1] * p0[0]])
    HS = np.array(HS); ctr = hull2.mean(0); hc = min(a * ctr[0] + b * ctr[1] + c for a, b, c in planes) if planes else 1.0
    hsi = HalfspaceIntersection(HS, np.array([ctr[0], ctr[1], max(0.05, 0.3 * hc)])); Vl = hsi.intersections
    Vl = Vl[np.unique(np.round(Vl, 4), axis=0, return_index=True)[1]]; ch = ConvexHull(Vl)
    S = []
    for sm, eq in zip(ch.simplices, ch.equations):
        t = Vl[sm]; nn = np.cross(t[1] - t[0], t[2] - t[0]); S.append(sm if nn @ eq[:3] > 0 else sm[[0, 2, 1]])
    S = np.array(S); used = np.unique(S); mp = -np.ones(len(Vl), int); mp[used] = np.arange(len(used)); Vl = Vl[used]; S = mp[S]
    est = np.min([Xl[:, 0] * a + Xl[:, 1] * b + c for a, b, c in planes], 0) if planes else np.zeros(len(Xl))
    err = np.abs(np.clip(est, 0, None) - Xl[:, 2])
    print(f"  {h['hold_id']} {h['source_id']}: 판 {len(planes)}장, 꼭짓점 {len(Vl)}, 삼각형 {len(S)}, 점 오차 중앙 {np.median(err):.2f} / 90% {np.percentile(err, 90):.2f}cm, "
          f"벽판 법선 {np.round(n, 2)}, 최고 높이 {Vl[:, 2].max():.1f}cm")
    Vv = m + Vl[:, :1] * a1 + Vl[:, 1:2] * a2 + Vl[:, 2:3] * n
    col = np.median(Cs[Hs > 1.0], 0) if (Hs > 1.0).sum() > 50 else np.median(Cs, 0)
    topf = np.array([not np.allclose(Vl[t, 2], 0, atol=1e-3) for t in S])            # 윗면(벽판에 안 닿은 면)
    return Vv, S, np.tile(col, (len(Vv), 1)), dict(m=m, n=n, poly=poly, top=(Vv, S[topf]), hmax=float(Vl[:, 2].max()), others=others)


def simplify_to(poly, K):
    for eps in np.arange(0.4, 15, 0.2):
        sp = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), float(eps), True)[:, 0].astype(float)
        if len(sp) == K: return sp
        if len(sp) < K: break
    return None


def build_layout(h, cfg, c):
    """사람이 사진 위에 그려 준 면 구조(layout)대로: 바깥 꼭짓점 = 외곽선 꼭짓점, 안쪽 꼭짓점 위치·높이와 가장자리 높이는 3D 점에 맞춤.
    layout = {photo_pts: {이름: [px, py]}, outline: [이름...](바깥 한 바퀴), faces: [[이름...], ...]}"""
    from scipy.optimize import least_squares
    lay = cfg["layout"]; names = lay["outline"]; K = len(names); m, n, a1, a2 = c["m"], c["n"], c["a1"], c["a2"]
    pp = {k: np.array([v[0], -v[1]], float) for k, v in lay["photo_pts"].items()}          # 사진 y 는 아래 방향 → 뒤집음
    # 바닥 윤곽 = 벽판 기준으로 솟은 점(0.6cm 넘게)의 볼록 윤곽 → 꼭짓점 K개.
    # (정면에서 그린 외곽선은 기운 판에선 솟은 능선이 비친 자리라 바닥과 다름 — 판이 52도 기울면 16cm 높이가 옆으로 12cm 밀려 보임)
    Xw = np.column_stack([c["Lw"], c["Hw"]]); up = Xw[Xw[:, 2] > 0.6][:, :2]
    g = np.round(up).astype(int); g0 = g.min(0); occ = np.zeros(tuple(g.max(0) - g0 + 1), np.uint8); np.add.at(occ, tuple((g - g0).T), 1)
    occ = cv2.morphologyEx((occ >= 1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))      # 점이 듬성듬성한 곳도 이어 붙이고
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))                              # 흩어진 잡음 점은 제거
    nl, lb, st, _ = cv2.connectedComponentsWithStats(occ); occ = (lb == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    pts = (np.argwhere(occ) + g0).astype(np.float32)
    sp = cv2.convexHull(pts)[:, 0].astype(float)
    while len(sp) > K:                                                # 가장 덜 꺾인 꼭짓점부터 빼서 K개로
        a_, b_, c_ = np.roll(sp, 1, 0), sp, np.roll(sp, -1, 0)
        ar = np.abs((b_ - a_)[:, 0] * (c_ - a_)[:, 1] - (c_ - a_)[:, 0] * (b_ - a_)[:, 1]); sp = np.delete(sp, np.argmin(ar), 0)
    if len(sp) != K: raise SystemExit(f"바닥 윤곽을 꼭짓점 {K}개로 못 만듦: {h['hold_id']}")
    src = np.array([pp[k] for k in names])

    def sim2(a, b):                                                  # b ≈ s R a + t
        ma, mb = a.mean(0), b.mean(0); A0, B0 = a - ma, b - mb; U, S_, Vt = np.linalg.svd(B0.T @ A0)
        Dm = np.diag([1, np.sign(np.linalg.det(U @ Vt))]); R_ = U @ Dm @ Vt; s_ = (S_ * np.diag(Dm)).sum() / (A0 ** 2).sum()
        return lambda x: s_ * x @ R_.T + (mb - s_ * R_ @ ma)
    best = (1e18, None)
    for q in (sp, sp[::-1]):                                         # 사진 꼭짓점 ↔ 외곽선 꼭짓점: 돌려 가며 가장 잘 맞는 짝
        for k in range(K):
            dst = np.roll(q, -k, 0); e = np.linalg.norm(sim2(src, dst)(src) - dst, axis=1).mean()
            if e < best[0]: best = (e, dst)
    dst = best[1]; Hm, _ = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), 0)
    inn = [k for k in pp if k not in names]; ni = len(inn)
    ixy = cv2.perspectiveTransform(np.array([pp[k] for k in inn], np.float32).reshape(-1, 1, 2), Hm)[:, 0].astype(float) if ni else np.zeros((0, 2))
    Bl = dst.copy(); Il = ixy                                         # 이미 벽판 좌표 (u, v)
    e1_ = np.roll(Bl, -1, 0) - Bl; e2_ = np.roll(Bl, -2, 0) - np.roll(Bl, -1, 0); ccw = (e1_[:, 0] * e2_[:, 1] - e1_[:, 1] * e2_[:, 0]).sum() > 0
    X = Xw[Xw[:, 2] > -1]
    if len(X) > 30000: X = X[np.random.default_rng(0).choice(len(X), 30000, replace=False)]
    kd = cKDTree(X[:, :2]); allnames = names + inn; ix = {k: i for i, k in enumerate(allnames)}
    tris, quads = [], []
    for f in lay["faces"]:
        v = [ix[k] for k in f]; tris += [[v[0], v[j], v[j + 1]] for j in range(1, len(v) - 1)]
        if len(v) > 3: quads.append(v)
    tris = np.array(tris); N = len(X)

    def unpack(x):                                                   # x = [안쪽 (u,v,h)...] + [가장자리 높이 K] + [가장자리 이동 (du,dv) K]
        I = x[:3 * ni].reshape(ni, 3); dB = x[3 * ni + K:].reshape(K, 2)
        return np.concatenate([Bl + dB, I[:, :2]]), np.concatenate([x[3 * ni:3 * ni + K], I[:, 2]])

    def surface(UV, Hh, pts):
        out = np.full(len(pts), np.nan)
        for t in tris:
            a, b, cc = UV[t]; v0, v1 = b - a, cc - a; den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-9: continue
            d = pts - a; u = (d[:, 0] * v1[1] - v1[0] * d[:, 1]) / den; v = (v0[0] * d[:, 1] - d[:, 0] * v0[1]) / den
            k = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6); out[k] = Hh[t[0]] + u[k] * (Hh[t[1]] - Hh[t[0]]) + v[k] * (Hh[t[2]] - Hh[t[0]])
        return out

    def resid(x):
        UV, Hh = unpack(x); est = surface(UV, Hh, X[:, :2]); r = np.where(np.isfinite(est), est, 0.0) - X[:, 2]   # 볼륨 밖은 벽(높이 0)
        P3 = np.column_stack([UV, Hh]); pl = []
        for q in quads:                                              # 네 꼭짓점 면은 평평하게
            nn = np.cross(P3[q[1]] - P3[q[0]], P3[q[2]] - P3[q[0]]); nn /= np.linalg.norm(nn) + 1e-9
            pl += [np.sqrt(N) * 0.3 * float((P3[j] - P3[q[0]]) @ nn) for j in q[3:]]
        return np.concatenate([r, pl, np.sqrt(N) * 0.02 * x[3 * ni:3 * ni + K]])  # 가장자리는 되도록 벽에 붙게
    x0 = []; lo_, hi_ = [], []
    for p_ in Il:
        nb = kd.query_ball_point(p_, 3.0); h0 = float(np.percentile(X[nb, 2], 70)) if len(nb) > 10 else 5.0
        x0 += [p_[0], p_[1], max(h0, 0.5)]; lo_ += [p_[0] - 10, p_[1] - 10, 0]; hi_ += [p_[0] + 10, p_[1] + 10, 60]
    x0 += [0.2] * K; lo_ += [0] * K; hi_ += [40] * K
    x0 += [0.0] * (2 * K); lo_ += [-6] * (2 * K); hi_ += [6] * (2 * K)
    r = least_squares(resid, np.array(x0), bounds=(lo_, hi_), loss="soft_l1", f_scale=0.5, max_nfev=300, diff_step=1e-3)
    x = r.x.copy(); hb_ = x[3 * ni:3 * ni + K]; hb_[hb_ < 0.8] = 0     # 0.8cm 안 되는 가장자리 높이는 벽에 붙임
    UV, Hh = unpack(x); est = surface(UV, Hh, X[:, :2]); err = np.abs(est - X[:, 2])[np.isfinite(est)]
    Bl = UV[:K]
    print(f"  {h['hold_id']} {h['source_id']}: 그려 준 면 {len(lay['faces'])}개, 점 오차 중앙 {np.median(err):.2f} / 90% {np.percentile(err, 90):.2f}cm, 벽판 법선 {np.round(n, 2)}")
    print("    꼭짓점 높이(cm):", {k: round(float(Hh[ix[k]]), 1) for k in allnames})
    for i_, k in enumerate(inn): print(f"    안쪽 꼭짓점 {k}: 사진에서 옮긴 자리에서 {np.linalg.norm(UV[K + i_] - Il[i_]):.1f}cm 이동")
    if os.environ.get("VOL_DEBUG"): np.savez(os.environ["VOL_DEBUG"], X=Xw, Bl=dst, Il=Il, UV=UV, Hh=Hh, tris=tris)
    # 입체: 윗면 + (가장자리가 떠 있으면) 옆면 + 바닥
    Vl = [np.array([UV[i][0], UV[i][1], Hh[i]]) for i in range(K + ni)]; base = list(range(K))
    for i in range(K):
        if Hh[i] > 0: base[i] = len(Vl); Vl.append(np.array([UV[i][0], UV[i][1], 0.0]))
    Vl = np.array(Vl); top = []
    for t in tris:
        a, b, cc = UV[t]; top.append(t if (b - a)[0] * (cc - a)[1] - (cc - a)[0] * (b - a)[1] > 0 else t[[0, 2, 1]])
    S = list(top)
    for i in range(K):
        j = (i + 1) % K; i0, j0 = (i, j) if ccw else (j, i)
        for t in ([base[i0], base[j0], j0], [base[i0], j0, i0]):
            if len(set(t)) == 3: S.append(np.array(t))
    for k in range(1, K - 1): S.append(np.array([base[0], base[k + 1], base[k]] if ccw else [base[0], base[k], base[k + 1]]))
    S = np.array(S); Vv = m + Vl[:, :1] * a1 + Vl[:, 1:2] * a2 + Vl[:, 2:3] * n
    Cs, Hs = c["Cs"], c["Hs"]; col = np.median(Cs[Hs > 1.0], 0) if (Hs > 1.0).sum() > 50 else np.median(Cs, 0)
    return Vv, S, np.tile(col, (len(Vv), 1)), dict(m=m, n=n, poly=c["poly"], top=(Vv, np.array(top)), hmax=float(Vl[:, 2].max()), others=c["others"])


def color_name(rgb):
    import colorsys
    hh, ss, vv = colorsys.rgb_to_hsv(*np.clip(rgb, 0, 1))
    if vv < 0.3 or (ss < 0.25 and vv < 0.45): return "black"
    if ss > 0.35 and (hh < 0.05 or hh > 0.93): return "red"
    return None


WALLM = trimesh.load(D + "parts/wall.ply", process=False)


def flatten_wall(info, tops=()):
    """볼륨(+위에 붙은 홀드) 자리 벽을 볼륨이 붙은 벽판 평면으로 (메울 때 옆 판 높이가 번져 볼륨을 덮던 것).
    둘레 BAND cm 안에서 벽판보다 튀어나온 부분도 평면으로 내림 — 단, 그 바깥이 다른 벽판(모서리 건너편)이면 그대로 둠. 근처 벽 삼각형은 잘게 나눈 뒤"""
    global WALLM
    BAND = 8.0
    m, n, poly = info["m"], info["n"], info["poly"]; Vw_, Fw_ = np.asarray(WALLM.vertices), np.asarray(WALLM.faces); Cw_ = WALLM.visual.vertex_colors[:, :3] / 255.0
    pz = lambda xy: m[2] - (n[0] * (xy[:, 0] - m[0]) + n[1] * (xy[:, 1] - m[1])) / n[2]
    polys = [np.array(poly, float)] + [np.array(t, float) for t in tops]
    def closest(xy):
        bd = np.full(len(xy), np.inf); bp = xy.copy()
        for a in polys:
            b = np.roll(a, -1, 0); ab = b - a
            t = np.clip(((xy[:, None] - a[None]) * ab[None]).sum(2) / ((ab * ab).sum(1)[None] + 1e-12), 0, 1)
            C_ = a[None] + t[..., None] * ab[None]; d = np.linalg.norm(C_ - xy[:, None], axis=2); j = d.argmin(1); dj = d[np.arange(len(xy)), j]
            u = dj < bd; bd[u] = dj[u]; bp[u] = C_[np.arange(len(xy)), j][u]
        return bd, bp
    dist = lambda xy: closest(xy)[0]
    def inside(xy):
        o = np.zeros(len(xy), bool)
        for a in polys: o |= MPath(a).contains_points(xy)
        return o
    allp = np.concatenate(polys); lo, hi = allp.min(0) - BAND - 4, allp.max(0) + BAND + 4; fc = Vw_[Fw_].mean(1)
    near = np.where(((Vw_[Fw_][:, :, :2] >= lo) & (Vw_[Fw_][:, :, :2] <= hi)).all(2).any(1))[0]
    near = near[inside(fc[near, :2]) | (dist(fc[near, :2]) < BAND + 2) | np.array([inside(Vw_[f, :2]).any() for f in Fw_[near]])]
    sv, sf = trimesh.remesh.subdivide_to_size(Vw_, Fw_[near], max_edge=1.5)
    keep = np.setdiff1d(np.arange(len(Fw_)), near)
    V2 = np.concatenate([Vw_, sv]); F2 = np.concatenate([Fw_[keep], sf + len(Vw_)])
    C2 = np.concatenate([Cw_, Cw_[cKDTree(Vw_).query(sv)[1]]])
    xy = V2[:, :2]; c = np.where(((xy >= lo) & (xy <= hi)).all(1))[0]
    ins = inside(xy[c]); dd, cp = closest(xy[c]); dirv = (xy[c] - cp) / np.maximum(dd, 1e-6)[:, None]
    far = cp + dirv * (BAND + 5); hf = ZW(far) - pz(far); main = np.isfinite(hf) & (np.abs(hf) < 1.5)   # 바깥쪽이 같은 벽판인가
    hv_ = V2[c, 2] - pz(xy[c])
    w = np.where(ins, 1.0, np.where(main & (hv_ > 0.3), np.clip(1 - (dd - 3) / (BAND - 3), 0, 1), np.clip(1 - dd / 3.0, 0, 1)))
    V2[c, 2] = (1 - w) * V2[c, 2] + w * pz(xy[c])
    WALLM = trimesh.Trimesh(V2, F2, vertex_colors=np.column_stack([(np.clip(C2, 0, 1) * 255).astype(np.uint8), np.full(len(V2), 255, np.uint8)]), process=False)
    WALLM.remove_unreferenced_vertices()
    print("  볼륨 자리 벽을 벽판 평면으로: 벽 삼각형", len(Fw_), "→", len(WALLM.faces))


def surf_z(top, S, xy):
    """볼륨 윗면을 정면(z)으로 내려다볼 때의 높이 (없으면 nan)"""
    T2 = top[S][:, :, :2]; out = np.full(len(xy), np.nan)
    for t, t3 in zip(T2, top[S]):
        a, b, c = t; v0, v1 = b - a, c - a; den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-9: continue
        d = xy - a; u = (d[:, 0] * v1[1] - v1[0] * d[:, 1]) / den; v = (v0[0] * d[:, 1] - d[:, 0] * v0[1]) / den
        inn = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        z = t3[0, 2] + u * (t3[1, 2] - t3[0, 2]) + v * (t3[2, 2] - t3[0, 2]); out[inn] = np.fmax(out[inn], z[inn])
    return out


def mk(Vx, Fx, Cx):
    m_ = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vx), o3d.utility.Vector3iVector(Fx))
    m_.vertex_colors = o3d.utility.Vector3dVector(np.clip(Cx, 0, 1)); m_.remove_unreferenced_vertices(); m_.compute_vertex_normals(); return m_


drop = set(); before = {}
for c in CF:
    h = find(c)
    if h is None: print("!! 볼륨을 못 찾음", c); continue
    before[h["hold_id"]] = o3d.io.read_triangle_mesh(D + h["file"])
    Vv, Fv, Cv, info = build_volume(h, c); vm = mk(Vv, Fv, Cv); tops = []
    o3d.io.write_triangle_mesh(D + h["file"], vm, write_ascii=False)
    n = info["n"]; X = np.asarray(vm.vertices); e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    h.update(is_volume=True, mesh_detail="volume_lowpoly", wall_normal=np.round(n, 3).tolist(), wall_point_cm=np.round(info["m"], 2).tolist(),
             protrusion_cm=round(info["hmax"], 1), n_tris=int(len(vm.triangles)), center_cm=np.round(X.mean(0), 2).tolist(),
             bbox_min_cm=np.round(X.min(0), 2).tolist(), bbox_max_cm=np.round(X.max(0), 2).tolist(),
             width_cm=round(float(np.ptp(X @ e1)), 1), height_cm=round(float(np.ptp(X @ e2)), 1))
    top, S = info["top"]; Pp = MPath(info["poly"])
    for o in H:
        if o is h: continue
        q = np.concatenate([np.array(x) for x in polys_of(o)]) if polys_of(o) else None
        if q is None: continue
        frac = Pp.contains_points(q).mean()
        if frac > 0.25 and not o.get("problem_ids") and not o.get("source_id"):       # 문제 소속 없는 조각이 볼륨에 걸쳐 있으면 볼륨의 일부 → 삭제
            drop.add(o["hold_id"]); print("  볼륨에 걸친 조각 삭제:", o["hold_id"], o["color"], f"{o['width_cm']}x{o['height_cm']}cm"); continue
        if frac > 0.3:                                               # 볼륨 위에 붙은 홀드: 볼륨 표면 아래로 들어간 부분을 표면으로
            om = o3d.io.read_triangle_mesh(D + o["file"]); OV = np.asarray(om.vertices).copy(); sz = surf_z(top, S, OV[:, :2])
            lift_ = np.isfinite(sz) & (OV[:, 2] < sz); OV[lift_, 2] = sz[lift_]; om.vertices = o3d.utility.Vector3dVector(OV); om.compute_vertex_normals()
            above = np.isfinite(sz) & (OV[:, 2] > sz + 1.0)                # 볼륨 위로 나온 부분의 색으로 홀드 색 다시 (볼륨 색이 섞여 있었음)
            if above.sum() > 30 and om.has_vertex_colors():
                cn = color_name(np.median(np.asarray(om.vertex_colors)[above], 0))
                if cn and cn != o["color"]: print("  홀드 색", o["hold_id"], o["color"], "→", cn); o["color"] = cn
            OF = np.asarray(om.triangles); flat = np.isfinite(sz) & (OV[:, 2] <= sz + 0.4)   # 볼륨 표면에 납작 붙은 자락은 잘라냄
            nflat = int(flat[OF].all(1).sum()); om.remove_triangles_by_mask(flat[OF].all(1)); om.remove_unreferenced_vertices()
            tm_ = trimesh.Trimesh(np.asarray(om.vertices), np.asarray(om.triangles), process=False)   # 떨어져 나온 작은 조각도 삭제
            if len(tm_.faces):
                cl = trimesh.graph.connected_component_labels(tm_.face_adjacency, node_count=len(tm_.faces)); cn = np.bincount(cl)
                om.remove_triangles_by_mask(cn[cl] < 0.2 * cn.max()); om.remove_unreferenced_vertices()
            om.compute_vertex_normals(); o3d.io.write_triangle_mesh(D + o["file"], om, write_ascii=False); o["n_tris"] = int(len(om.triangles))
            print("  볼륨 위 홀드", o["hold_id"], o["source_id"], "꼭짓점", int(lift_.sum()), "개 올림, 납작한 자락", nflat, "면 잘라냄")
            o["on_volume"] = h["hold_id"]; tops += [np.array(x) for x in polys_of(o)]
    flatten_wall(info, tops)

for hid in drop:
    o = next(x for x in H if x["hold_id"] == hid); os.remove(D + o["file"]) if os.path.exists(D + o["file"]) else None
H[:] = [x for x in H if x["hold_id"] not in drop]

WALLM.export(D + "parts/wall.ply")
# ---- 전체 다시 모으기
allV, allF, allC, allL = [], [], [], []; off = 0
for k, f in [(0, "parts/wall.ply")] + [(int(x["hold_id"][1:]), x["file"]) for x in H]:
    m_ = o3d.io.read_triangle_mesh(D + f); V_ = np.asarray(m_.vertices)
    allV.append(V_); allF.append(np.asarray(m_.triangles) + off); allC.append(np.asarray(m_.vertex_colors) if m_.has_vertex_colors() else np.full((len(V_), 3), .6))
    allL.append(np.full(len(m_.triangles), k, np.int16)); off += len(V_)
full = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.concatenate(allV)), o3d.utility.Vector3iVector(np.concatenate(allF)))
full.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(allC)); full.compute_vertex_normals()
o3d.io.write_triangle_mesh(D + "wall_cm_full.ply", full, write_ascii=False); np.save(D + "face_hold_label.npy", np.concatenate(allL))
J["wall"]["n_holds"] = len(H); J["wall"]["n_tris_holds"] = int(sum(x["n_tris"] for x in H))
json.dump(J, open(D + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PJ = json.load(open(D + "sim_export/problems.json", encoding="utf-8"))
for p in PJ["problems"]:
    p["target_hold_ids"] = [x["hold_id"] for x in H if p["problem_id"] in x["problem_ids"]]; tg = set(p["target_hold_ids"])
    json.dump(dict(problem=p, wall=J["wall"], holds=[dict(hold_id=x["hold_id"], role="target" if x["hold_id"] in tg else "notTarget",
                                                          **{k: v for k, v in x.items() if k != "hold_id"}) for x in H]),
              open(D + f"sim_export/problems/{p['problem_id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(PJ, open(D + "sim_export/problems.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("볼륨", len(before), "개 다시 만듦, 합친 조각", len(drop))

# ---- 미리 보기: 볼륨마다 [이전 | 지금] 세 방향
if PREVIEW:
    TW = TH = 420; rows = []
    fm = trimesh.Trimesh(np.concatenate(allV), np.concatenate(allF), process=False); lab = np.concatenate(allL)
    for hid, old in before.items():
        h = next(x for x in H if x["hold_id"] == hid); c = (np.array(h["bbox_min_cm"]) + np.array(h["bbox_max_cm"])) / 2; n = np.array(h["wall_normal"])
        size = max(h["width_cm"], h["height_cm"]) + 15
        dirs = [n, n + 1.2 * np.cross([0, 1, 0], n), n - 0.9 * np.cross([0, 1, 0], n) + 0.5 * np.array([0, 1, 0])]
        cells = []
        for mesh_, tag in ((None, "now"), (old, "before")):
            for d in dirs:
                d = d / np.linalg.norm(d)
                if mesh_ is None:
                    cc = fm.triangles_center; s = np.linalg.norm(cc - c, axis=1) < size; tm = trimesh.Trimesh(fm.vertices, fm.faces[s], process=False); fl = lab[s]
                else:
                    tm = trimesh.Trimesh(np.asarray(old.vertices), np.asarray(old.triangles), process=False); fl = np.ones(len(tm.faces))
                X, fi = trimesh.sample.sample_surface(tm, 2_500_000, seed=0); N = tm.face_normals[fi]
                rgt = np.cross([0, 1, 0], d); rgt /= np.linalg.norm(rgt); up = np.cross(d, rgt); Y = X - c
                sc = TW / size; px = (TW / 2 + (Y @ rgt) * sc).astype(int); py = (TH / 2 - (Y @ up) * sc).astype(int)
                ok = (px >= 0) & (px < TW) & (py >= 0) & (py < TH); L_ = np.array([-0.35, 0.55, 0.75]) @ np.stack([rgt, up, d]); L_ /= np.linalg.norm(L_)
                sh = np.abs(N @ L_) * 0.8 + 0.2; base = np.where((fl[fi] > 0)[:, None], [0.45, 0.55, 0.95], [0.8, 0.8, 0.8])
                o_ = np.argsort((Y @ d)[ok]); im = np.full((TH, TW, 3), 255, np.float32)
                im[py[ok][o_], px[ok][o_]] = (base[ok] * sh[ok, None])[o_] * 255; im = im.astype(np.uint8)
                cv2.putText(im, f"{tag} {hid}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2); cells.append(im)
        rows.append(np.vstack([np.hstack(cells[:3]), np.hstack(cells[3:])]))
    cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(PREVIEW); print("미리 보기", PREVIEW)
