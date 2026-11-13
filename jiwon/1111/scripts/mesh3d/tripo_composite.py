"""받은 3D(Tripo GLB)의 홀드 모양을 우리 벽에 합성한다.
  위치·크기·돌출(벽에서 나온 높이)은 우리 것, 홀드 겉모양은 GLB 조각. 벽과 K2(평면으로 맞춘 볼륨)는 우리 것 그대로.
  짝: tripo/pairs.json (match_tool.html 에서 맞춘 묶음: 우리 홀드 여러 개 ↔ 조각 여러 개)
방법 (묶음마다, 그다음 홀드마다):
  1) 우리 홀드 둘레의 면(벽·볼륨 면)에 평면을 맞춰 바닥으로 삼고, 조각도 제 둘레 면에 평면을 맞춤
  2) 바닥에서 본 윤곽의 가운데·퍼진 정도(2차 모멘트)가 같아지게 조각을 옮기고 늘림 (길쭉하면 방향도 맞춤)
  3) 높이는 우리 홀드의 돌출에 맞춰 늘림
  4) 우리 메시의 그 홀드 자리는 바닥 평면으로 눌러 펴고 그 위에 조각을 얹음. 색은 가까운 우리 꼭짓점에서
쓰는 것: tripo/composite/composite_mesh.npz (V F C L), composite.ply, report.json
사용: python tripo_composite.py
"""
import json, os, numpy as np, cv2
from scipy.spatial import cKDTree

B = "out/mesh3d/bkred_1102/"; T_ = B + "tripo/"; O_ = T_ + "composite/"; os.makedirs(O_, exist_ok=True); KEEP = {32, 50, 97, 59, 132, 18, 41, 70, 84, 130, 51, 1003}   # KEEP: 우리 것을 그대로 두는 홀드 — K2, 손으로 다듬은 R1~R9·H051, 스케치대로 만든 H1003 (11/11 사용자 "우리 모양 유지")
SRC = [("wall_left", 0), ("wall_right", 100)]                    # 받은 GLB 들: (이름, 조각 번호 시작). 조각 번호 = GLB 안의 번호 + 시작 번호
gx, gf_, gp, gs = [], [], [], []
for si, (nm, base) in enumerate(SRC):
    if not os.path.exists(T_ + nm + "_parts.npz"): continue
    G = np.load(T_ + nm + "_parts.npz"); A = np.load(T_ + nm + "_T.npz"); off = sum(len(x) for x in gx)
    gx.append(float(A["sc"]) * G["V"].astype(float) @ A["R"].T + A["t"]); gf_.append(G["F"].astype(np.int64) + off); gp.append(G["P"].astype(np.int64) + base); gs.append(np.full(len(G["V"]), si))
GX = np.concatenate(gx); GF = np.concatenate(gf_); GP = np.concatenate(gp); GS = np.concatenate(gs); gfp = GP[GF[:, 0]]
M = np.load(B + "final/relief_mesh.npz"); V, F, L, C = M["V"].astype(float), M["F"], M["L"].astype(int), M["C"].copy(); fl = L[F[:, 2]]; used = np.zeros(len(V), bool); used[F.ravel()] = True
J = json.load(open(B + "final/viewer3d.json", encoding="utf-8")); HID = {h["k"]: h["hold_id"] for h in J["holds"]}; PAIRS = json.load(open(T_ + "pairs.json", encoding="utf-8"))["groups"]
kt_all = cKDTree(V[used]); ui = np.where(used)[0]; GI = {si: np.where(GS == si)[0] for si in np.unique(GS)}; KG = {si: cKDTree(GX[ix]) for si, ix in GI.items()}   # 둘레 면은 같은 GLB 안에서만 찾음 (두 GLB 가 겹치는 곳이 있음)


def plane(ring, hint):                                             # 점들에 평면 (RANSAC). 법선은 hint 쪽
    rg = np.random.default_rng(0); best = (0, None)
    for _ in range(400):
        q = ring[rg.choice(len(ring), 3, replace=False)]; nn = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(nn)
        if l < 1e-9: continue
        nn /= l; inl = np.abs((ring - q[0]) @ nn) < 0.7
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    R_ = ring[best[1]]; o = R_.mean(0); nn = np.linalg.svd(R_ - o)[2][2]; return o, (nn if nn @ hint > 0 else -nn)


def frame(n):                                                      # 바닥 위 두 축: e1 가로, e2 위쪽
    e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1); return e1, np.cross(n, e1)


def base_of(pts, tree, allpts, member, hint, dflt=None):           # 덩어리 둘레(1.5~7cm)의 다른 꼭짓점으로 바닥 평면
    idx = np.unique(np.concatenate(tree.query_ball_point(pts[::max(1, len(pts) // 400)], 7.0))).astype(int); idx = idx[~member[idx]] if member is not None else idx
    if len(idx) >= 30:
        d = cKDTree(pts).query(allpts[idx])[0]; idx = idx[d > 1.5]
    if len(idx) >= 30: return plane(allpts[idx], hint)
    return (pts[np.argsort(pts @ hint)[:max(3, len(pts) // 30)]].mean(0), hint) if dflt is None else dflt


def moments(tri2):                                                 # 윤곽(삼각형들을 칠한 그림)의 가운데·공분산·넓이 (cm)
    lo = tri2.reshape(-1, 2).min(0) - 1; s = 4.0; n = np.ceil((tri2.reshape(-1, 2).max(0) + 1 - lo) * s).astype(int) + 1; im = np.zeros((n[1], n[0]), np.uint8)
    cv2.fillPoly(im, list(((tri2 - lo) * s).astype(np.int32)), 1); ys, xs = np.nonzero(im); p = np.stack([xs, ys], 1) / s + lo; return p.mean(0), np.cov(p.T), len(p) / s ** 2, (im, lo, s)


def fit(gv, gf, ov, of_, hint):
    """조각(꼭짓점 gv, 면 gf)을 우리 홀드(꼭짓점 ov, 면 of_ — 둘 다 자기 번호 0부터)에 맞춘 새 꼭짓점 좌표와 기록"""
    o, n = OB; e1, e2 = frame(n); og, ng = GBASE; g1, g2 = frame(ng)
    oa = np.stack([(ov - o) @ e1, (ov - o) @ e2], 1); oh = (ov - o) @ n; ga = np.stack([(gv - og) @ g1, (gv - og) @ g2], 1); gh = (gv - og) @ ng
    co, So, ao, _ = moments(oa[of_]); cg, Sg, ag, _ = moments(ga[gf]); wo, Uo = np.linalg.eigh(So); wg, Ug = np.linalg.eigh(Sg)
    iso = np.sqrt(ao / ag) * np.eye(2); Am = iso; how = "크기만"
    if wo[1] / wo[0] > 1.25 and wg[1] / wg[0] > 1.25:              # 둘 다 길쭉하면 긴 방향을 맞추고 방향별로 늘림
        for sgn in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            Ug2 = Ug * np.array(sgn); Rm = Uo @ Ug2.T
            if np.linalg.det(Rm) > 0 and abs(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))) < 40: Am = Uo @ np.diag(np.sqrt(wo / wg)) @ Ug2.T; how = f"방향 {np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0])):+.0f}°·늘림 {np.sqrt(wo / wg)[1]:.2f}/{np.sqrt(wo / wg)[0]:.2f}"; break
    na = (ga - cg) @ Am.T + co; Ho = np.percentile(oh[oh > 0.3], 97) if (oh > 0.3).sum() > 5 else max(oh.max(), 0.5); Hg = np.percentile(gh[gh > 0.05], 97) if (gh > 0.05).sum() > 5 else max(gh.max(), 0.1)
    nh = np.clip(gh * Ho / Hg, -0.5, None); _, _, _, (imo, lo, s) = moments(oa[of_]); im2 = np.zeros_like(imo); cv2.fillPoly(im2, list(((na[gf] - lo) * s).astype(np.int32)), 1)
    iou = (imo & im2).sum() / max((imo | im2).sum(), 1)
    big = cv2.dilate(imo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(4 * s) + 1, int(4 * s) + 1))); big = np.pad(big, 4)                 # 우리 윤곽을 2cm 넓힌 것: 그 밖으로 나간 면은 버림 (테이프 띠 등)
    cp = ((na[gf].mean(1) - lo) * s).astype(int) + 4; okf = (cp >= 0).all(1) & (cp[:, 0] < big.shape[1]) & (cp[:, 1] < big.shape[0]); okf[okf] = big[cp[okf, 1], cp[okf, 0]] > 0; fit.keep = okf
    return o + na[:, :1] * e1 + na[:, 1:] * e2 + nh[:, None] * n, dict(trimmed=int((~okf).sum()), how=how, iou=round(float(iou), 2), height_ours=round(float(Ho), 1), height_glb=round(float(Hg), 1), area_ratio=round(float(ao / ag), 2))


newV, newF, newC, newL, report = [], [], [], [], []; flat = np.zeros(len(V), bool); base_label = {}
for grp in PAIRS:
    ks = [k for k in grp["ks"] if (fl == k).sum() >= 4]
    if not ks: continue
    gsel = np.isin(gfp, grp["pieces"]); gvi = np.unique(GF[gsel]); gmap = -np.ones(len(GX), int); gmap[gvi] = np.arange(len(gvi)); gf = gmap[GF[gsel]]; gv = GX[gvi]
    hint = np.array([0.0, 0, 1.0]); gmem = np.zeros(len(GX), bool); gmem[gvi] = True; si_ = int(np.bincount(GS[gvi]).argmax()); GBASE = base_of(gv, KG[si_], GX[GI[si_]], gmem[GI[si_]], hint)
    msel = np.isin(L, ks) & used; mem_u = msel[ui]; ov_i = np.where(msel)[0]; OB = base_of(V[ov_i], kt_all, V[ui], mem_u, hint)
    omap = -np.ones(len(V), int); omap[ov_i] = np.arange(len(ov_i)); osel = np.isin(fl, ks) & msel[F].all(1); X1, r1 = fit(gv, gf, V[ov_i], omap[F[osel]], hint)        # 묶음 전체로 한 번
    own = np.array(ks)[np.argmin(np.stack([cKDTree(V[used & (L == k)]).query(X1[gf].mean(1))[0] for k in ks]), 0)] if len(ks) > 1 else np.full(len(gf), ks[0])       # 면마다 가장 가까운 우리 홀드
    for k in ks:
        fs = gf[own == k]
        if len(fs) < 20: report.append(dict(hold=HID.get(k, k), pieces=grp["pieces"], skipped="조각에서 이 홀드에 해당하는 면이 거의 없음")); continue
        if k in KEEP: report.append(dict(hold=HID.get(k, k), pieces=grp["pieces"], kept="우리 것 그대로")); continue
        vi = np.unique(fs); vm = -np.ones(len(gv), int); vm[vi] = np.arange(len(vi)); sub_v, sub_f = (X1[vi] if len(ks) > 1 else gv[vi]), vm[fs]
        mk = (L == k) & used; ki = np.where(mk)[0]; OB = base_of(V[ki], kt_all, V[ui], mk[ui] if True else None, hint); km = -np.ones(len(V), int); km[ki] = np.arange(len(ki)); kf = km[F[(fl == k) & mk[F].all(1)]]
        if len(ks) > 1: GBASE = OB                                  # 나눈 조각은 이미 우리 자리에 와 있으니 같은 바닥으로
        Xn, r = fit(sub_v, sub_f, V[ki], kf, hint); sub_f = sub_f[fit.keep]; vk = np.unique(sub_f); vm2 = -np.ones(len(Xn), int); vm2[vk] = np.arange(len(vk)); Xn, sub_f = Xn[vk], vm2[sub_f]
        col = C[ki][cKDTree(V[ki]).query(Xn)[1]]; off = sum(len(x) for x in newV); newV.append(Xn); newF.append(sub_f + off); newC.append(col); newL.append(np.full(len(Xn), k))
        o, n = OB; flat[ki] = True; V[ki] = V[ki] - np.clip((V[ki] - o) @ n, 0, None)[:, None] * n                                                   # 우리 홀드 자리는 바닥으로 눌러 폄
        nb = L[ui][np.unique(np.concatenate(kt_all.query_ball_point(V[ki][::max(1, len(ki) // 200)], 6.0))).astype(int)]; nb = nb[~np.isin(nb, ks)]; base_label[k] = int(np.bincount(nb).argmax()) if len(nb) else 0
        report.append(dict(hold=HID.get(k, k), pieces=grp["pieces"], faces=int(len(sub_f)), group=r1 if len(ks) > 1 else None, **r))
for k, bl in base_label.items(): L[(L == k)] = bl                  # 눌러 편 자리는 그 둘레의 번호(벽 또는 볼륨)
n0 = len(V); V2 = np.concatenate([V] + newV); F2 = np.concatenate([F] + [f + n0 for f in newF]); C2 = np.concatenate([C] + newC); L2 = np.concatenate([L] + newL)
np.savez_compressed(O_ + "composite_mesh.npz", V=V2.astype(np.float32), F=F2.astype(np.uint32), C=C2.astype(np.uint8), L=L2.astype(np.uint16)); json.dump(report, open(O_ + "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
import trimesh
trimesh.Trimesh(V2, F2, vertex_colors=np.column_stack([C2, np.full(len(C2), 255)]), process=False).export(O_ + "composite.ply")
def dump(nm, Vv, Ff, Cc, Ll):                                      # 나란히 보기(compare3d.html)용: pos f32 | idx u32 | col u8 | (2바이트 맞춤) | lab u16
    pad = b"\0" * ((3 * len(Cc)) % 2)                             # 색(꼭짓점마다 3바이트) 뒤를 2바이트 단위로 맞춤. 색 배열이 실수형일 때 길이를 잘못 세어 오른쪽 GLB 가 안 떴었음
    open(O_ + nm + ".bin", "wb").write(Vv.astype(np.float32).tobytes() + Ff.astype(np.uint32).tobytes() + Cc.astype(np.uint8).tobytes() + pad + Ll.astype(np.uint16).tobytes())
    json.dump(dict(n=len(Vv), m=len(Ff)), open(O_ + nm + ".json", "w"))
M0 = np.load(B + "final/relief_mesh.npz"); dump("ours", M0["V"], M0["F"], M0["C"], M0["L"]); dump("comp", V2, F2, C2, L2)
json.dump([dict(k=h["k"], id=h["hold_id"], src=h.get("source_id"), color=h["color"], problems=h["problem_ids"], c=h["center_cm"]) for h in J["holds"]], open(O_ + "holds.json", "w", encoding="utf-8"), ensure_ascii=False)
p2k = {i: g["ks"][0] for g in PAIRS for i in g["pieces"] if g["ks"]}; u0 = np.zeros(len(M0["V"]), bool); u0[M0["F"].ravel()] = True; mcol = {k: M0["C"][u0 & (M0["L"] == k)].mean(0) for k in set(p2k.values()) if (u0 & (M0["L"] == k)).any()}
for si, ix in GI.items():                                          # 받은 GLB 그대로 (우리 벽 좌표에 맞춘 것): 짝지어진 조각은 그 홀드의 번호·색
    loc = -np.ones(len(GX), np.int64); loc[ix] = np.arange(len(ix)); fs = GF[GS[GF[:, 0]] == si]; pc = GP[ix]; lab = np.array([p2k.get(int(i), 0) for i in np.unique(pc)])[np.searchsorted(np.unique(pc), pc)]
    col = np.full((len(ix), 3), 172.0); [col.__setitem__(lab == k, c) for k, c in mcol.items()]; dump("glb" + "LR"[si], GX[ix], loc[fs], col, lab)
for r in report: print(r["hold"], "← 조각", r["pieces"], r.get("kept") or r.get("skipped") or f"겹침 {r['iou']} · {r['how']} · 높이 우리 {r['height_ours']}cm (조각 {r['height_glb']}cm) · 면 {r['faces']} (윤곽 밖 {r['trimmed']}면 버림)")
print("합성: 꼭짓점", len(V2), "면", len(F2), "| 바꾼 홀드", len(newV), "개")
