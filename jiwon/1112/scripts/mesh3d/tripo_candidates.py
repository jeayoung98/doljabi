"""4분할 화면(compare3d.html)에서 홀드마다 모양을 골라 섞을 수 있게, 홀드별 후보 모양을 같은 자리·같은 크기로 맞춰 내보낸다.
후보: O = 우리가 만든 것, L = 받은 3D 왼쪽 벽, R = 받은 3D 오른쪽 벽 (짝: tripo/pairs.json)
홀드마다 바닥 평면 좌표(가로 a, 세로 b, 높이 h)로 후보의 꼭짓점·면과, 위에서 본 높이 지도(0.5cm 칸)를 저장 → 화면이 가중치대로 높이를 섞음.
쓰는 것 (tripo/composite/): cand.json, cand_v.bin (f32 a b h), cand_f.bin (u32), cand_h.bin (f32 높이 지도), base.bin·base.json (짝 있는 홀드 자리를 모두 눌러 편 우리 벽), skirt_i.bin·skirt_p.bin (홀드 둘레 벽 자락의 펴기 전 자리)
붙은 홀드 전부 떼기 (11/11 밤 사용자: '내가 지정한 부분이 아니더라도 홀드들이 여러 개 붙어 있다면 다 띄워서 개별로 관리. 홀드 위에 홀드, 위아래로 붙은 홀드가 같이 묶인 경우가 많다') → split_crease: 높이 지도에서 골을 찾아 확실한 경우만 나눔.
덩어리 쪼개기 (11/11 저녁 사용자: R4 위 작은 홀드·R3 아래 3개·H051 옆 다운홀드는 별개 홀드라 분리, 볼륨 홀드를 작은 것으로 바꾸니 삼각뿔에 구멍 → 메움, 색은 문제 색으로): 받은 조각 하나에 홀드가 여럿 붙어 있으면 모양대로 쪼개 홀드마다 따로 고르게 함.
원칙 (11/11 밤 사용자, 그 뒤): '위치·크기·회전까지 내가 신경 쓰기 힘들다. 선택했다는 건 그걸 그대로 쓰고 싶다는 것' → 받은 조각은 2·3번 칸에서 보이는 자리·크기·각도 그대로 넣는다. 우리 홀드에 맞춰 늘리고 돌리지 않음. 벽 깊이와 기울기만 그 자리의 우리 벽에 맞춤(조각 밑동이 우리 벽에 닿게).
그 전 (11/11 밤 사용자): 자동으로 정하지 말고 사용자가 1 우리 3D · 2 왼쪽 벽 · 3 오른쪽 벽에서 전부 직접 골라 벽을 만든다 → 우리 홀드 전부와 받은 조각 전부(짝 없는 것은 5000+조각번호)를 후보로 내보내고, 처음엔 빈 벽. 고른 것은 pairs.json 의 picks {홀드: 출처}.
그 전 원칙 (11/11 밤 사용자): 우리 3D 는 위치·각도·크기만 보고, 홀드는 전부 왼쪽·오른쪽 벽 것을 가져와 예쁘게. 짝 없는 조각은 자동으로 짝지음(auto_pairs.json 에 기록).
그 전 원칙 (11/11 사용자): 섞지 않는다 — 홀드마다 '우리 것' 또는 '받은 것' 하나를 통째로. 받은 홀드는 늘리거나 자르지 않고 우리 홀드 자리·바닥면에 놓음(크기 배율 하나, 높이는 우리 높이). 벽·손으로 고친 홀드(KEEP)·짝 없는 홀드는 우리 3D.
 - 바닥면: 홀드가 얹힌 곳(벽 또는 볼륨 면)의 둘레 꼭짓점에 맞춘 평면. 받은 조각은 벽과 만나는 테두리를 그 평면에 앉힘 → 벽에 묻히지도, 떠서 틈이 보이지도 않게.
 - 볼륨 위에 얹힌 홀드: 볼륨 조각 안에서 그 자리를 펴서 메움 (전에는 구멍으로 남았음).
사용: python tripo_candidates.py
"""
import json, os, numpy as np, cv2
from scipy.spatial import cKDTree
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

B = "out/mesh3d/bkred_1102/"; T_ = B + "tripo/"; O_ = T_ + "composite/"; os.makedirs(O_, exist_ok=True); STEP = 0.5; SKIRT = 6.0; FLAT_R = 2.5; ZB = -1.5       # SKIRT: 홀드 둘레 몇 cm 까지 벽을 펴는가 (FLAT_R 안쪽은 완전히, 그 밖은 서서히), ZB: 조각 밑동을 바닥 밑으로 넣는 깊이
KEEP = set()       # 11/11 밤 사용자: '우리 3D 는 위치·각도·크기만 보고, 홀드는 전부 받은 것' → 손으로 고친 홀드를 우리 모양으로 두던 규칙을 끔 (전에는 {32, 50, 97, 59, 132, 18, 41, 70, 84, 130, 51, 1003, 1004, 1005})
SRC = [("wall_left", 0, "L"), ("wall_right", 100, "R")]; gx, gf_, gp, gs = [], [], [], []; NW, HASWALL = {}, {}
for si, (nm, base, key) in enumerate(SRC):
    G = np.load(T_ + nm + "_parts.npz"); A = np.load(T_ + nm + "_T.npz"); off = sum(len(x) for x in gx)
    gx.append(float(A["sc"]) * G["V"].astype(float) @ A["R"].T + A["t"]); gf_.append(G["F"].astype(np.int64) + off); gp.append(G["P"].astype(np.int64) + base); gs.append(np.full(len(G["V"]), si)); NW[si] = A["R"] @ np.array([0.0, 0, 1.0]); HASWALL[si] = nm == "wall_left"   # NW: 그 GLB 에서 벽 밖을 보는 방향
GX = np.concatenate(gx); GF = np.concatenate(gf_); GP = np.concatenate(gp); GS = np.concatenate(gs); gfp = GP[GF[:, 0]]; gfs = GS[GF[:, 0]]
M = np.load(B + "final/relief_mesh.npz"); V, F, L, C = M["V"].astype(float), M["F"], M["L"].astype(int), M["C"]; fl = L[F[:, 2]]; used = np.zeros(len(V), bool); used[F.ravel()] = True
J = json.load(open(B + "final/viewer3d.json", encoding="utf-8")); HM = {h["k"]: h for h in J["holds"]}; PJ = json.load(open(T_ + "pairs.json", encoding="utf-8")); PAIRS = PJ["groups"]
# ---- 짝지어진 조각과 (정면에서) 절반 넘게 겹치는 짝 없는 우리 홀드 → 그 묶음의 홀드에 합침. 색이 같거나 맞닿아 있을 때만
PXM = 2.0; x0_, y0_ = V[used][:, :2].min(0) - 5; wm, hm_ = (np.ceil((V[used][:, :2].max(0) + 5 - [x0_, y0_]) * PXM).astype(int) + 1).tolist(); paired = {k for g in PAIRS for k in g["ks"]}; ALIAS = {}
limg = np.zeros((hm_, wm), np.int32); px_ = lambda t: np.stack([(t[..., 0] - x0_) * PXM, (y0_ + hm_ / PXM - t[..., 1]) * PXM], -1).astype(np.int32)
for k in np.unique(fl):
    if k > 0 and k not in paired and k in HM and (fl == k).sum() >= 8: cv2.fillPoly(limg, list(px_(V[F[fl == k]][:, :, :2])), int(k))
area = np.bincount(limg.ravel()); kt_u = cKDTree(V[used]); ui = np.where(used)[0]
for g in PAIRS:
    ks0 = [k for k in g["ks"] if (fl == k).sum() >= 4]
    if not ks0: continue
    pm = np.zeros((hm_, wm), np.uint8); cv2.fillPoly(pm, list(px_(GX[GF[np.isin(gfp, g["pieces"])]][:, :, :2])), 1); pm = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * PXM) + 1,) * 2))
    cnt = np.bincount(limg[pm > 0], minlength=len(area)); kt = cKDTree(V[np.isin(L, ks0) & used])
    for u in np.where((cnt > 0.5 * np.maximum(area, 1)) & (area > 20))[0]:
        if u == 0 or u in ALIAS or HM[u]["problem_ids"]: continue                                             # 문제에 든 홀드는 제 번호를 지킴
        uv_ = np.where((L == u) & used)[0]; near = (kt.query(V[uv_])[0] < 2.0).any(); same = HM[u]["color"] in {HM[k]["color"] for k in ks0 if k in HM}
        nbl = L[ui][np.unique(np.concatenate(kt_u.query_ball_point(V[uv_][::max(1, len(uv_) // 150)], 2.5))).astype(int)]; nbl = nbl[nbl != u]
        if len(nbl) and np.isin(nbl, ks0).mean() > 0.6: continue                                               # 둘레의 대부분이 그 홀드 = 볼륨 위에 얹힌 홀드 → 따로 둠
        if near or same:
            k = ks0[int(np.argmin([cKDTree(V[(L == k) & used]).query(V[(L == u) & used].mean(0)[None])[0][0] for k in ks0]))]; ALIAS[int(u)] = int(k)
            print(f"  합침: {HM[u]['hold_id']} ({HM[u]['color']}) → {HM[k]['hold_id']} (조각 {g['pieces']} 과 {cnt[u] / area[u]:.0%} 겹침, {'맞닿음' if near else '색 같음'})")
for u, k in ALIAS.items(): L[L == u] = k
fl = L[F[:, 2]]
ui = np.where(used)[0]; kt_all = cKDTree(V[ui]); GI = {si: np.where(GS == si)[0] for si in np.unique(GS)}; KG = {si: cKDTree(GX[ix]) for si, ix in GI.items()}; HINT = np.array([0.0, 0, 1.0])



def plane(ring, hint):
    rg = np.random.default_rng(0); best = (0, None)
    for _ in range(400):
        q = ring[rg.choice(len(ring), 3, replace=False)]; nn = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(nn)
        if l < 1e-9: continue
        nn /= l; inl = np.abs((ring - q[0]) @ nn) < 0.7
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    R_ = ring[best[1]]; o = R_.mean(0); nn = np.linalg.svd(R_ - o)[2][2]; return o, (nn if nn @ hint > 0 else -nn)


def frame(n): e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1); return e1, np.cross(n, e1)


def sstep(d): t = np.clip((d - FLAT_R) / (SKIRT - FLAT_R), 0, 1); return t * t * (3 - 2 * t)          # 홀드에서 떨어진 거리 → 0 = 완전히 폄, 1 = 그대로


def bnd(f):                                                        # 열린 가장자리의 변 (한 면에만 속한 변)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); _, inv, c = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); return e[c[np.ravel(inv)] == 1]


def ring_idx(mk, r=7.0):                                           # 덩어리(mk: 꼭짓점 전체에 대한 참/거짓) 둘레 r cm 안의 다른 꼭짓점 (ui 기준 번호)
    pts = V[mk & used]; idx = np.unique(np.concatenate(kt_all.query_ball_point(pts[::max(1, len(pts) // 400)], r))).astype(int); return idx[~mk[ui][idx]]


def parent_lab(mk):                                                # 이 덩어리가 얹혀 있는 것: 0 = 벽, 아니면 둘레에 가장 많은 (더 큰) 홀드 번호 = 볼륨
    lab = L[ui][ring_idx(mk)]
    if not len(lab): return 0
    bc = np.bincount(lab); t = int(bc.argmax()); return t if (t != 0 and NV[t] > (mk & used).sum() and bc[t] >= 0.5 * len(lab) and bc[t] >= 1.5 * bc[0]) else 0      # 둘레의 절반 이상이 그 홀드이고 벽보다 1.5배 넘게 많을 때만 '얹혀 있다'고 봄


def base_of(pts, tree, allpts, member, lab=None, want=0):          # 덩어리 둘레(1.5~7cm)의 다른 꼭짓점으로 바닥 평면. lab 을 주면 얹혀 있는 것(want: 벽 0 또는 볼륨 번호)의 꼭짓점이 충분할 때 그것만 씀
    idx = np.unique(np.concatenate(tree.query_ball_point(pts[::max(1, len(pts) // 400)], 7.0))).astype(int); idx = idx[~member[idx]]
    if len(idx) >= 30: idx = idx[cKDTree(pts).query(allpts[idx])[0] > 1.5]
    if lab is not None and (lab[idx] == want).sum() >= (60 if want == 0 else 30): idx = idx[lab[idx] == want]
    if len(idx) >= 30: return plane(allpts[idx], HINT)
    return pts[np.argsort(pts @ HINT)[:max(3, len(pts) // 30)]].mean(0), HINT


def glb_base(gv, gf, si, gmem):                                    # 받은 3D 조각의 바닥 평면 = 조각이 벽과 만나는 자리
    if HASWALL[si]:                                                # 벽 조각이 있는 GLB: 둘레의 벽으로 방향을 잡고, 높이는 조각의 열린 테두리(벽과 만나는 선)에 맞춤 — 조각이 벽보다 1.5~2cm 위에서 잘려 있어서 그대로 두면 떠 보임
        o0, n0 = base_of(gv, KG[si], GX[GI[si]], gmem[GI[si]]); bv = np.unique(bnd(gf))
        if len(bv) >= 40:
            o1, n1 = plane(gv[bv], n0)
            if n1 @ n0 > 0.87: return o1, n1
            return o0 + n0 * np.percentile((gv[bv] - o0) @ n0, 25), n0
        lo_ = np.percentile((gv - o0) @ n0, 2); return (o0 + n0 * lo_ if lo_ > 0 else o0), n0                                    # 닫힌 덩어리가 떠 있으면 밑바닥까지 올림
    nw = NW[si]; tri = gv[gf]; nr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); ar = np.linalg.norm(nr, axis=1) / 2; back = (nr @ nw) / (2 * ar + 1e-12) < -0.5
    if ar[back].sum() > 0.08 * ar.sum() and back.sum() >= 30:                                         # 벽을 보는 면(뒷면)이 넉넉하면 그 면에
        o, n = plane(tri[back].reshape(-1, 3), nw); return o, n
    e1 = np.cross([0, 1, 0], nw); e1 /= np.linalg.norm(e1); e2 = np.cross(nw, e1); ab = np.stack([gv @ e1, gv @ e2], 1); lo = ab.min(0) - 1; sc_ = 4.0     # 아니면 정면 윤곽 둘레(가장 넓은 단면)의 꼭짓점에
    n_ = np.ceil((ab.max(0) + 1 - lo) * sc_).astype(int) + 1; im = np.zeros((n_[1], n_[0]), np.uint8); cv2.fillPoly(im, list(((ab[gf] - lo) * sc_).astype(np.int32)), 1)
    cs, _ = cv2.findContours(im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cp = np.concatenate([c[:, 0] for c in cs]) / sc_ + lo; rim = cKDTree(cp).query(ab)[0] < 0.6
    if rim.sum() < 20: return gv[np.argsort(gv @ nw)[:max(3, len(gv) // 30)]].mean(0), nw
    o = gv[rim].mean(0); n = np.linalg.svd(gv[rim] - o)[2][2]; return o, (n if n @ nw > 0 else -n)


def moments(tri2):
    lo = tri2.reshape(-1, 2).min(0) - 1; s = 4.0; n = np.ceil((tri2.reshape(-1, 2).max(0) + 1 - lo) * s).astype(int) + 1; im = np.zeros((n[1], n[0]), np.uint8)
    cv2.fillPoly(im, list(((tri2 - lo) * s).astype(np.int32)), 1); ys, xs = np.nonzero(im); p = np.stack([xs, ys], 1) / s + lo; return p.mean(0), np.cov(p.T), len(p) / s ** 2, (im, lo, s)


def fit(gv, gf, ov, of_, OB, GBASE):                               # 받은 조각을 통째로 우리 홀드 자리에 놓음 — 늘리거나 자르지 않음. 크기는 배율 하나(우리 넓이에 맞춤), 바닥면 안에서 ±30° 안으로 돌려 윤곽이 가장 잘 겹치는 각도, 높이는 우리 높이
    o, n = OB; e1, e2 = frame(n); og, ng = GBASE; g1, g2 = frame(ng)
    oa = np.stack([(ov - o) @ e1, (ov - o) @ e2], 1); oh = (ov - o) @ n; ga = np.stack([(gv - og) @ g1, (gv - og) @ g2], 1); gh = (gv - og) @ ng
    co, So, ao, (imo, lo, s) = moments(oa[of_]); cg, Sg, ag, (img, log_, _) = moments(ga[gf]); sc = np.sqrt(ao / ag); PD = 60; big = np.pad(imo, PD); best = (-1.0, 0.0, 0.0)
    for deg in np.arange(-30, 30.1, 3):
        t = np.radians(deg); A = sc * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); tr = s * (A @ (log_ - cg) + co - lo) + PD
        wp = cv2.warpAffine(img, np.column_stack([A, tr]).astype(np.float64), (big.shape[1], big.shape[0]), flags=cv2.INTER_NEAREST); iou = (big & wp).sum() / max((big | wp).sum(), 1)
        if iou - 0.003 * abs(deg) > best[0]: best = (iou - 0.003 * abs(deg), float(deg), float(iou))                                             # 비슷하면 덜 돌린 쪽
    t = np.radians(best[1]); A = sc * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); na = (ga - cg) @ A.T + co
    wp = cv2.warpAffine(img, np.column_stack([A, s * (A @ (log_ - cg) + co - lo) + PD]).astype(np.float64), (big.shape[1], big.shape[0]), flags=cv2.INTER_NEAREST); bs = (best[2], 0, 0)
    for dx in range(-12, 13, 4):                                   # 자리도 ±3cm 안에서 윤곽이 가장 잘 겹치는 곳으로 (우리 윤곽이 한쪽으로 번져 있으면 가운데가 치우침)
        for dy in range(-12, 13, 4):
            w2 = np.roll(np.roll(wp, dy, 0), dx, 1); iou = (big & w2).sum() / max((big | w2).sum(), 1) - 0.004 * np.hypot(dx, dy) / 4
            if iou > bs[0]: bs = (iou, dx, dy)
    na = na + np.array([bs[1], bs[2]]) / s; best = (best[0], best[1], float(max(best[2], bs[0])))
    Ho = np.percentile(oh[oh > 0.3], 97) if (oh > 0.3).sum() > 5 else max(oh.max(), 0.5); Hg = np.percentile(gh[gh > 0.05], 97) if (gh > 0.05).sum() > 5 else max(gh.max(), 0.1)
    fit.sc = float(sc); fit.hs = float(Ho / Hg); return np.column_stack([na, np.clip(gh * Ho / Hg, ZB, None)]), best[2], best[1]


def iou_of(ab, f, oab, of_):                                       # 정면 윤곽이 겹치는 정도
    lo = np.minimum(ab.min(0), oab.min(0)) - 1; s = 4.0; n = np.ceil((np.maximum(ab.max(0), oab.max(0)) + 1 - lo) * s).astype(int) + 1; m1 = np.zeros((n[1], n[0]), np.uint8); m2 = m1.copy()
    cv2.fillPoly(m1, list(((ab[f] - lo) * s).astype(np.int32)), 1); cv2.fillPoly(m2, list(((oab[of_] - lo) * s).astype(np.int32)), 1); return float((m1 & m2).sum() / max((m1 | m2).sum(), 1))


def close_rim(abh, f):                                             # 열린 가장자리를 밑으로 1.5cm 내려 막음 → 홀드 밑으로 속이 들여다보이는 틈이 안 생김
    be = bnd(f)
    if not len(be): return abh, f
    bv = np.unique(be); m = -np.ones(len(abh), int); m[bv] = len(abh) + np.arange(len(bv)); low = abh[bv].copy(); low[:, 2] -= 1.5
    return np.concatenate([abh, low]), np.concatenate([f, np.stack([be[:, 0], be[:, 1], m[be[:, 1]]], 1), np.stack([be[:, 0], m[be[:, 1]], m[be[:, 0]]], 1)])


def hmap(abh, f, a0, b0, w, h):                                    # 위에서 본 높이 지도: 면 위에 점을 촘촘히 뿌려 칸마다 가장 높은 값
    t = abh[f]; d1 = t[:, 1, :2] - t[:, 0, :2]; d2 = t[:, 2, :2] - t[:, 0, :2]; ar = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); cnt = np.clip(np.ceil(ar / 0.03).astype(int), 1, 400); rep = np.repeat(np.arange(len(f)), cnt)
    rg = np.random.default_rng(1); r1 = np.sqrt(rg.random(len(rep))); r2 = rg.random(len(rep)); p = (1 - r1)[:, None] * t[rep, 0] + (r1 * (1 - r2))[:, None] * t[rep, 1] + (r1 * r2)[:, None] * t[rep, 2]; p = np.concatenate([p, abh])
    ia = np.floor((p[:, 0] - a0) / STEP).astype(int); ib = np.floor((p[:, 1] - b0) / STEP).astype(int); ok = (ia >= 0) & (ia < w) & (ib >= 0) & (ib < h); g = np.full(w * h, -1.0); np.maximum.at(g, ib[ok] * w + ia[ok], p[ok, 2]); g = g.reshape(h, w)
    occ = ndimage.binary_closing(g > -0.9, iterations=1); gm = ndimage.grey_dilation(g, size=3); g = np.where(g > -0.9, g, np.where(occ, gm, 0.0)); return np.clip(g, 0, None).astype(np.float32)


# ---- 얹힌 관계(부모 볼륨) 찾기, 홀드 안에 갇힌 '벽 번호' 섬을 그 홀드에 넣기
def count_nv(): return np.bincount(L[used], minlength=int(L.max()) + 1)
NV = count_nv(); LABS = [int(u) for u in np.unique(L[used]) if u > 0 and NV[u] >= 4]; PAR = {u: parent_lab(L == u) for u in LABS}
# ---- 짝 없는 받은 조각 ↔ 짝 없는 우리 홀드를 자동으로 짝지음: 이미 짝지어진 이웃 조각들이 옮겨진 만큼 조각을 옮겨 보고, 그 근처(25cm)의 우리 홀드에 놓았을 때 윤곽이 가장 잘 겹치는 것
EXJ = json.load(open(T_ + "extra_pairs.json", encoding="utf-8")) if os.path.exists(T_ + "extra_pairs.json") else {}; NOAUTO = EXJ.get("no_auto", {})
usedp = {int(pc) for g in PAIRS + EXJ.get("groups", []) for pc in g["pieces"]} | set(NOAUTO.get("pieces", [])) | {70, 71}; usedk = {int(k) for g in PAIRS + EXJ.get("groups", []) for k in g["ks"]} | set(NOAUTO.get("ks", [])) | set(PJ.get("none") or [])
def piece_of(pc, si): gsel = (gfp == pc) & (gfs == si); gvi = np.unique(GF[gsel]); gmap = -np.ones(len(GX), int); gmap[gvi] = np.arange(len(gvi)); gmem = np.zeros(len(GX), bool); gmem[gvi] = True; return GX[gvi], gmap[GF[gsel]], gmem
def ours_of(k): mk = (L == k) & used; ki = np.where(mk)[0]; km = -np.ones(len(V), int); km[ki] = np.arange(len(ki)); return base_of(V[ki], kt_all, V[ui], mk[ui], L[ui], PAR.get(k, 0)), ki, km[F[(fl == k) & mk[F].all(1)]]
AUTO = []; freek = [k for k in LABS if k in HM and k not in usedk and NV[k] >= 40 and (fl == k).sum() >= 30]; kcen = {k: V[(L == k) & used].mean(0)[:2] for k in freek}
for si, (nm, base, key) in enumerate(SRC):
    src_, dst_ = [], []
    for g in PAIRS:
        pcs = [i for i in g["pieces"] if base <= i < base + 100]; ks = [k for k in g["ks"] if NV[k] >= 4]
        if pcs and ks: src_.append(GX[np.isin(GP, pcs)].mean(0)[:2]); dst_.append(V[np.isin(L, ks) & used].mean(0)[:2])
    if len(src_) < 3: continue
    src_ = np.array(src_); dst_ = np.array(dst_); kt_s = cKDTree(src_); trials = []
    for pc in [int(i) for i in np.unique(GP[GS == si]) if int(i) not in usedp]:
        gv, gf, gmem = piece_of(pc, si)
        if len(gf) < 300: continue
        c = gv.mean(0)[:2]; dd, ii = kt_s.query(c, min(4, len(src_))); w = 1 / (dd + 5.0); c2 = c + ((dst_[ii] - src_[ii]) * w[:, None]).sum(0) / w.sum(); GB = None
        for k in freek:
            if np.linalg.norm(kcen[k] - c2) > 25: continue
            if GB is None: GB = glb_base(gv, gf, si, gmem)
            OB, ki, kf = ours_of(k)
            if len(kf) < 20: continue
            _, iou, deg = fit(gv, gf, V[ki], kf, OB, GB); trials.append((iou, pc, k, deg, fit.sc))
    scs = np.median([t[4] for t in trials if t[0] >= 0.6]) if any(t[0] >= 0.6 for t in trials) else 1.0
    for iou, pc, k, deg, sc in sorted(trials, reverse=True):       # 겹침이 큰 것부터 하나씩 (조각 하나 ↔ 홀드 하나), 크기 배율이 다른 짝들과 너무 다르면 버림
        if iou < 0.5 or pc in usedp or k in usedk or not (0.6 < sc / scs < 1.6): continue
        usedp.add(pc); usedk.add(k); AUTO.append(dict(ks=[int(k)], pieces=[int(pc)], auto=True, iou=round(iou, 2), hold_id=HM[k]["hold_id"], src=key))
json.dump(dict(note="tripo_candidates.py 가 돌 때마다 다시 만드는 자동 짝. 틀린 것은 extra_pairs.json 의 no_auto {pieces: [], ks: []} 에 넣으면 빠짐.", groups=AUTO), open(T_ + "auto_pairs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"  자동 짝 {len(AUTO)}개:", ", ".join(f"{g['hold_id']}↔{g['src']}{g['pieces'][0]}({g['iou']})" for g in AUTO)); PAIRS = PAIRS + AUTO
PK = {int(k) for k in LABS if k in HM and (fl == k).sum() >= 4}                                     # 조각으로 따로 그리는 홀드 = 우리 홀드 전부 (사용자가 하나씩 골라 넣음)
E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0); z = (L == 0) & used; zz = z[E[:, 0]] & z[E[:, 1]]
comp = connected_components(coo_matrix((np.ones(zz.sum()), (E[zz, 0], E[zz, 1])), shape=(len(V),) * 2), directed=False)[1]; comp[~z] = -1; sz = np.bincount(comp[z]); main = int(sz.argmax())
ce = E[z[E[:, 0]] ^ z[E[:, 1]]]; zi = np.where(z[ce[:, 0]], ce[:, 0], ce[:, 1]); hi = np.where(z[ce[:, 0]], ce[:, 1], ce[:, 0]); nisl = 0
for c in np.unique(comp[zi]):
    if c == main or sz[c] > 4000: continue
    u, cnt = np.unique(L[hi[comp[zi] == c]], return_counts=True); top = [int(x) for x in u if all(PAR.get(int(y), 0) == x for y in u if y != x)]     # 둘레 홀드들의 부모가 그 안에 있으면 부모(볼륨) 것으로
    t = top[0] if top else int(u[cnt.argmax()])
    if t in PK or PAR.get(t, 0) in PK: L[comp == c] = t; nisl += int(sz[c])
fl = L[F[:, 2]]; NV = count_nv(); PAR = {u: parent_lab(L == u) for u in LABS}
KIDS = {}
for u, p in PAR.items():
    if p in PK: KIDS.setdefault(p, []).append(u)
print(f"  홀드 안에 갇힌 벽 번호 꼭짓점 {nisl}개를 그 홀드에 넣음 | 볼륨 위에 얹힌 홀드: " + ", ".join(f"{HM[p]['hold_id']} ← {[HM[u]['hold_id'] if u in HM else u for u in us]}" for p, us in KIDS.items()))

# ---- 깨끗한 벽 (11/11 밤 사용자: "4번 벽이 울퉁불퉁하고 잘려 있다 → 판판하게 정리하고 잘린 영역은 조금 더 넓혀 줘", 판마다 격자를 그린 그림과 함께)
# 홀드를 뺀 우리 벽 꼭짓점을 평평한 판 몇 장으로 나누고(판끼리 만나는 선은 두 평면이 만나는 곧은 선), 정면에서 본 높이 z = f(x, y) 로 벽을 다시 만든다. 가장자리는 패인 곳을 메우고 WALL_EXT 만큼 넓힘.
WALL_TOL = 2.0; WALL_EXT = 15.0; RS = 2.0; GRID = 1.5
def lsq_plane(P): o = P.mean(0); n = np.linalg.svd(P - o)[2][2]; return o, (n if n[2] > 0 else -n)
def fit_wall():
    W = V[(L == 0) & used]; lo = W[:, :2].min(0) - 10; gi = np.floor((W[:, :2] - lo) / 4.0).astype(int); gw, gh = gi.max(0) + 2; rg = np.random.default_rng(0); left = np.ones(len(W), bool); planes = []; reg = -np.ones(len(W), int)
    for it in range(14):
        idx = np.where(left)[0]
        if len(idx) < 0.02 * len(W): break
        best = (0, None); near = idx
        for j in range(1500):
            a = idx[rg.integers(len(idx))]
            if j % 50 == 0: near = idx[np.linalg.norm(W[idx, :2] - W[a, :2], axis=1) < 70]
            if len(near) < 3: continue
            q = W[np.concatenate([[a], near[rg.integers(len(near), size=2)]])]; nn = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(nn)
            if l < 50: continue
            nn /= l; inl = np.abs((W[idx] - q[0]) @ nn) < WALL_TOL
            if inl.sum() > best[0]: best = (inl.sum(), inl)
        if best[1] is None: break
        sel = idx[best[1]]
        for _ in range(3): o, n = lsq_plane(W[sel]); sel = idx[np.abs((W[idx] - o) @ n) < WALL_TOL]
        img = np.zeros((gh, gw), np.uint8); img[gi[sel, 1], gi[sel, 0]] = 1; img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); lab, nl = ndimage.label(img)          # 이어진 덩어리 중 가장 큰 것만
        if nl == 0: break
        cnt = np.bincount(lab[gi[sel, 1], gi[sel, 0]], minlength=nl + 1); cnt[0] = 0; keep = sel[lab[gi[sel, 1], gi[sel, 0]] == cnt.argmax()]; left[keep if len(keep) >= 0.015 * len(W) else sel] = False
        if len(keep) < 0.015 * len(W): continue
        o, n = lsq_plane(W[keep])
        if abs(n[2]) < 0.3: continue                               # 정면에서 거의 옆으로 선 면(바닥 턱 등)은 벽 판으로 안 침
        same = [i for i, (o2, n2) in enumerate(planes) if n @ n2 > 0.9986 and abs((o - o2) @ n2) < 6.0 and abs((o2 - o) @ n) < 6.0]                # 나란하고 몇 cm 안인 면(벽 가장자리의 복원 오차)은 먼저 잡힌 큰 판에 합침 — 평면은 큰 판 것을 그대로
        if same: reg[keep] = same[0]
        else: planes.append((o, n)); reg[keep] = len(planes) - 1
    return W, planes, reg
WALLV, WPL, wreg = fit_wall(); NP_ = len(WPL); RLO = V[used][:, :2].min(0) - (WALL_EXT + 30); RW, RH = (np.ceil((V[used][:, :2].max(0) + WALL_EXT + 30 - RLO) / RS).astype(int) + 1).tolist()
vote = np.zeros((NP_, RH, RW), np.float32); ok_ = wreg >= 0; ci_ = np.floor((WALLV[ok_, :2] - RLO) / RS).astype(int); np.add.at(vote, (wreg[ok_], ci_[:, 1], ci_[:, 0]), 1.0)
vote = np.stack([cv2.GaussianBlur(v, (0, 0), 4.0) for v in vote]); REG = vote.argmax(0); known = vote.max(0) > 0.02; iy_, ix_ = ndimage.distance_transform_edt(~known, return_indices=True)[1]; REG = REG[iy_, ix_]      # 판 번호 지도: 꼭짓점 없는 칸(홀드 자리·바깥)은 가장 가까운 판
kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(60 / RS) + 1,) * 2); k8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(16 / RS) + 1,) * 2); NEAR = [cv2.dilate((REG == i).astype(np.uint8), kb) > 0 for i in range(NP_)]; NEAR8 = [cv2.dilate((REG == i).astype(np.uint8), k8) > 0 for i in range(NP_)]
cx_, cy_ = np.meshgrid(RLO[0] + (np.arange(RW) + 0.5) * RS, RLO[1] + (np.arange(RH) + 0.5) * RS)
def plane_z(i, x, y): o, n = WPL[i]; return o[2] - (n[0] * (x - o[0]) + n[1] * (y - o[1])) / n[2]
PT = np.zeros((NP_, NP_), int)                                     # 두 판이 만나는 모양: 1 = 튀어나온 모서리(둘 중 앞쪽 면이 벽), -1 = 들어간 모서리(둘 중 뒤쪽 면이 벽), 0 = 안 만남
for a_ in range(NP_):
    for b_ in range(a_ + 1, NP_):
        ma = (REG == a_) & NEAR[b_] & ~NEAR8[b_]; mb = (REG == b_) & NEAR[a_] & ~NEAR8[a_]
        if ma.sum() < 30 or mb.sum() < 30: continue
        da = float(np.mean(plane_z(a_, cx_[ma], cy_[ma]) - plane_z(b_, cx_[ma], cy_[ma]))); db = float(np.mean(plane_z(b_, cx_[mb], cy_[mb]) - plane_z(a_, cx_[mb], cy_[mb]))); big, oth = (da, db) if abs(da) >= abs(db) else (db, da); PT[a_, b_] = PT[b_, a_] = (0 if (abs(big) < 0.5 or (oth * big < 0 and abs(oth) >= 3.0)) else int(np.sign(big)))        # 한쪽이 뚜렷하고 다른 쪽이 크게 어긋나지 않으면 그 모양
SOFT = np.stack([cv2.GaussianBlur((REG == i).astype(np.float32), (0, 0), 4.0) for i in range(NP_)])           # 판의 번진 범위: 곧은 선으로 못 만나는 판 사이를 완만하게 잇는 데 씀
def wall_eval(xy):                                                 # 깨끗한 벽의 높이 z 와 그 자리의 판 번호
    xy = np.atleast_2d(xy); ci = np.floor((xy - RLO) / RS).astype(int); ci[:, 0] = np.clip(ci[:, 0], 0, RW - 1); ci[:, 1] = np.clip(ci[:, 1], 0, RH - 1); A = REG[ci[:, 1], ci[:, 0]]; zs = np.zeros(len(xy)); pi = A.copy()
    for i in range(NP_): m = A == i; zs[m] = plane_z(i, xy[m, 0], xy[m, 1])
    for b_ in range(NP_):
        m = NEAR[b_][ci[:, 1], ci[:, 0]] & (A != b_) & (PT[A, b_] != 0)
        if not m.any(): continue
        mi = np.where(m)[0]; zb = plane_z(b_, xy[mi, 0], xy[mi, 1]); ty = PT[A[mi], b_]; take = ((ty == 1) & (zb > zs[mi])) | ((ty == -1) & (zb < zs[mi])); zs[mi[take]] = zb[take]; pi[mi[take]] = b_
    for b_ in range(NP_):                                          # 두 평면이 그 자리에서 만나지 않는 판 사이(턱): 계단 대신 20cm 남짓에 걸쳐 완만하게
        sb = SOFT[b_][ci[:, 1], ci[:, 0]]; m = (sb > 0.02) & (A != b_) & (PT[A, b_] == 0)
        if not m.any(): continue
        mi = np.where(m)[0]; sa = SOFT[A[mi], ci[mi, 1], ci[mi, 0]]; w = sb[mi] / (sa + sb[mi] + 1e-9); zs[mi] = (1 - w) * zs[mi] + w * plane_z(b_, xy[mi, 0], xy[mi, 1])
    return zs, pi
print("  깨끗한 벽: 판", NP_, "장 —", "; ".join(f"판{i} 방향 {n.round(2)}" for i, (o, n) in enumerate(WPL)), "| 만나는 모양:", {f"{a_}-{b_}": ("튀어나옴" if PT[a_, b_] > 0 else "들어감") for a_ in range(NP_) for b_ in range(a_ + 1, NP_) if PT[a_, b_]})

def split_group(g):                                                # 한 묶음에 서로 떨어진 조각이 여럿 들어 있으면 가까운 것끼리 나눔 (홀드는 가장 가까운 조각 쪽으로)
    ks = [k for k in g["ks"] if (fl == k).sum() >= 4]; pcs = list(g["pieces"])
    if len(ks) < 2 or len(pcs) < 2 or len({pc >= 100 for pc in pcs}) > 1: return [g]
    pcn = {pc: GX[GP == pc].mean(0)[:2] for pc in pcs}; near = {k: min(pcs, key=lambda pc: np.linalg.norm(pcn[pc] - V[(L == k) & used].mean(0)[:2])) for k in ks}; have = sorted(set(near.values()))
    if len(have) < 2: return [g]
    att = {pc: (pc if pc in have else min(have, key=lambda q: np.linalg.norm(pcn[q] - pcn[pc]))) for pc in pcs}
    out = [dict(ks=[k for k in ks if near[k] == h], pieces=[pc for pc in pcs if att[pc] == h], auto=g.get("auto")) for h in have]
    print("  묶음 나눔:", [HM[k]["hold_id"] for k in ks], pcs, "→", [([HM[k]["hold_id"] for k in o["ks"]], o["pieces"]) for o in out]); return out
PAIRS = [sg for g in PAIRS for sg in split_group(g)]
EXTRA = json.load(open(T_ + "extra_pairs.json", encoding="utf-8"))["groups"] if os.path.exists(T_ + "extra_pairs.json") else []; PAIRS = PAIRS + EXTRA      # 추가 짝 (extra_pairs.json): 사용자가 말로 정한 것
cand = {}; fr = {}; UNIT = {}; GINFO = []; GTINT = {}; GST = {}; PSLOT = {}                         # UNIT: 묶음의 대표가 아닌 홀드 → 대표 홀드 (받은 모양을 쓰면 대표의 조각 하나가 묶음 전체를 대신함)
def hold_frame(k):
    if k not in fr:
        mk = (L == k) & used; ki = np.where(mk)[0]; OB = base_of(V[ki], kt_all, V[ui], mk[ui], L[ui], PAR.get(k, 0)); km = -np.ones(len(V), int); km[ki] = np.arange(len(ki)); kf = km[F[(fl == k) & mk[F].all(1)]]; fr[k] = (OB, ki, kf)
    return fr[k]
# ---- 받은 조각 놓기: GLB 를 벽 전체로 한 번 맞춘 자리(= 2·3번 칸에서 보이는 자리) 그대로. 조각마다 밑동 평면을 그 자리의 우리 벽 평면에 맞게 기울이고 화면 깊이 방향으로만 옮김
wi = np.where((L == 0) & used)[0]; kt_w2 = cKDTree(V[wi][:, :2])
def rot_between(a, b):
    v = np.cross(a, b); s_ = np.linalg.norm(v)
    if s_ < 1e-8: return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K * ((1 - float(a @ b)) / s_ ** 2)
def corr_of(gv, gf, si, gmem):                                     # (기울임, 축점, 옮김, 그 자리의 벽 방향). 둘레에 우리 벽이 없으면(볼륨 위 홀드) None → 그 조각이 얹힌 이웃 조각 것을 따라감
    og, ng = glb_base(gv, gf, si, gmem); c = gv.mean(0); cb = c - ((c - og) @ ng) * ng; d = gv - cb; rad = float(np.linalg.norm(d - (d @ ng)[:, None] * ng, axis=1).max())
    if len(kt_w2.query_ball_point(cb[:2], rad + 4.0)) < 40: return None
    q = gv[::max(1, len(gv) // 800)]; q = q - ((q - og) @ ng)[:, None] * ng; zw, pi = wall_eval(q[:, :2]); main = int(np.bincount(pi).argmax()); n = WPL[main][1]             # 조각 밑동이 덮는 자리의 깨끗한 벽
    R = rot_between(ng, n) if ((pi == main).mean() > 0.8 and ng @ n > 0.906) else np.eye(3); q2 = (q - cb) @ R.T + cb                           # 한 판 위에 있으면 그 판에 맞게 기울임, 두 판에 걸쳐 있으면 기울이지 않음
    return R, cb, np.array([0.0, 0.0, float(np.median(wall_eval(q2[:, :2])[0] - q2[:, 2]))]), n
def lump_tint(X, f, ks, prim):                                     # 홀드 여럿을 대신하는 덩어리의 꼭짓점 색
    colk = {k: np.clip(np.round(C[(L == k) & used].mean(0)), 1, 255) for k in ks}; mv = np.where(np.isin(L, ks) & used)[0]; nl = L[mv][cKDTree(V[mv]).query(X)[1]]; tint = np.zeros((len(X), 3), np.uint8)
    for k in ks: tint[nl == k] = colk[k]                           # 기본: 가장 가까운 우리 홀드의 색 (나란히 붙은 홀드 덩어리)
    oth = [k for k in ks if k != prim]
    if not oth: return tint
    tri = X[f]; ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1); rg = np.random.default_rng(0); P = tri[rg.choice(len(f), 15000, p=ar / ar.sum())].mean(1); left = np.ones(len(P), bool); pls = []; cov = 0.0; c0 = X.mean(0)
    for it in range(6):                                            # 덩어리에서 평평한 큰 면(볼륨의 면, 넓이의 8% 이상)을 찾음
        idx = np.where(left)[0]
        if len(idx) < 0.08 * len(P): break
        best = (0, None)
        for _ in range(400):
            q = P[idx[rg.choice(len(idx), 3, replace=False)]]; nn = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(nn)
            if l < 1e-6: continue
            nn /= l; inl = np.abs((P[idx] - q[0]) @ nn) < 0.5
            if inl.sum() > best[0]: best = (inl.sum(), inl)
        if best[0] < 0.08 * len(P): break
        o = P[idx[best[1]]].mean(0); n = np.linalg.svd(P[idx[best[1]]] - o)[2][2]; n = n if (o - c0) @ n > 0 else -n; inl = np.abs((P[idx] - o) @ n) < 0.5; pls.append((o, n)); cov += inl.sum() / len(P); left[idx[inl]] = False
    if cov < 0.35: return tint                                     # 평평한 면이 별로 없으면(볼륨이 아님) 기본 색칠 그대로
    prot = np.max([(X - o) @ n for o, n in pls], 0) > 0.6          # 볼륨 면 밖으로 0.6cm 넘게 솟은 꼭짓점 = 홀드
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = e[prot[e[:, 0]] & prot[e[:, 1]]]; comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(X),) * 2), directed=False)[1]
    mo = np.where(np.isin(L, oth) & used)[0]; dd, jj = cKDTree(V[mo]).query(X); lo_ = L[mo][jj]; tint[:] = colk[prim]
    for c in np.unique(comp[prot]):                                # 솟은 덩이마다 한 가지 색: 그 덩이에 가장 많이 가까운 우리 홀드 (너무 멀면 볼륨 색 그대로)
        m = prot & (comp == c)
        if m.sum() < 30 or np.median(dd[m]) > 12: continue
        u, cnt = np.unique(lo_[m], return_counts=True); tint[m] = colk[int(u[cnt.argmax()])]
    return tint
usedp2 = {int(pc) for g in PAIRS for pc in g["pieces"]} | {70, 71}; UNITS = []
for grp in PAIRS:
    for si, (nm, base, key) in enumerate(SRC):
        pcs = [int(i) for i in grp["pieces"] if base <= i < base + 100]
        if pcs: UNITS.append([si, key, pcs, grp])
for si, (nm, base, key) in enumerate(SRC):
    UNITS += [[si, key, [int(pc)], None] for pc in np.unique(GP[GS == si]) if int(pc) not in usedp2 and (gfp == pc).sum() >= 300]
for u in UNITS:
    si, key, pcs, grp = u; gsel = np.isin(gfp, pcs) & (gfs == si); gvi = np.unique(GF[gsel]); gmap = -np.ones(len(GX), int); gmap[gvi] = np.arange(len(gvi)); gmem = np.zeros(len(GX), bool); gmem[gvi] = True; u += [GX[gvi], gmap[GF[gsel]], corr_of(GX[gvi], gmap[GF[gsel]], si, gmem)]
for si in range(len(SRC)):                                          # 둘레에 벽이 없던 조각은 가장 가까운(얹혀 있는) 조각의 맞춤을 그대로 따라감 → 서로의 자리가 안 틀어짐
    have = [u for u in UNITS if u[0] == si and u[6] is not None]
    if not have: continue
    pts = np.concatenate([u[4][::20] for u in have]); own = np.concatenate([np.full(len(u[4][::20]), i) for i, u in enumerate(have)]); kt_h = cKDTree(pts)
    for u in UNITS:
        if u[0] == si and u[6] is None: u[6] = have[own[np.bincount(own[kt_h.query(u[4][::max(1, len(u[4]) // 300)])[1]]).argmax()]][6]; u.append("이웃 따라감")
# ---- 덩어리 쪼개기
SPLIT_FREE = set(EXJ.get("split_free", [])); MANUAL = EXJ.get("manual_split", {}); SPLIT_MORE = set(EXJ.get("split_more", [])); VOL3D = set(EXJ.get("volume3d", []))
ONLY = {int(x) for x in os.environ.get("ONLY_PIECES", "").replace(" ", "").split(",") if x}       # 이 조각들만 다시 만들어 화면 자료에 고쳐 넣기 (전체를 다시 만들면 15분쯤 걸려서). 예: ONLY_PIECES=121,107
def manual_split(gv, gf, si, gmem, spec, pc):                      # 손으로 찍은 씨앗에서 높이 지도를 따라 번져 나가며 나눔 (낮은 골짜기에서 만남, 막는 선은 못 넘음) → (꼭짓점별 부분 번호, 부분별 자리)
    import heapq
    og, ng = glb_base(gv, gf, si, gmem); e1, e2 = frame(ng); a = (gv - og) @ e1; b = (gv - og) @ e2; hs, ia, ib = height_map(a, b, np.clip((gv - og) @ ng, 0, None)); Hmax = float(hs.max()); H_, W_ = hs.shape; yy, xx = np.mgrid[:H_, :W_]
    def cell(p3): q = np.array(p3[:3], float) - og; v = int(np.argmin((a - q @ e1) ** 2 + (b - q @ e2) ** 2)); return int(ia[v]), int(ib[v])
    block = np.zeros(hs.shape, np.uint8)
    for p0, p1 in spec.get("walls", []): (x0, y0), (x1, y1) = cell(p0), cell(p1); dx, dy = x1 - x0, y1 - y0; cv2.line(block, (int(x0 - 0.4 * dx), int(y0 - 0.4 * dy)), (int(x1 + 0.4 * dx), int(y1 + 0.4 * dy)), 1, 2)
    ok = (hs > max(0.3, 0.05 * Hmax)) & (block == 0); seg = np.zeros(hs.shape, int); cost = Hmax - hs; heap = []; n = 0
    for i, sd in enumerate(spec["seeds"]):
        cx, cy = cell(sd); near = ((xx - cx) ** 2 + (yy - cy) ** 2 <= 16) & ok
        if not near.any(): continue
        py, px = np.unravel_index(np.argmax(np.where(near, hs, -1)), hs.shape)
        for y_, x_ in zip(*np.nonzero(((xx - px) ** 2 + (yy - py) ** 2 <= 4) & ok)): seg[y_, x_] = i + 1; n += 1; heapq.heappush(heap, (float(cost[y_, x_]), n, int(y_), int(x_)))
    while heap:                                                    # 가장 낮은 고개부터 차례로 번짐 (같으면 먼저 닿은 쪽)
        c, _, y_, x_ = heapq.heappop(heap); l = seg[y_, x_]
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            y2, x2 = y_ + dy, x_ + dx
            if 0 <= y2 < H_ and 0 <= x2 < W_ and ok[y2, x2] and seg[y2, x2] == 0: seg[y2, x2] = l; n += 1; heapq.heappush(heap, (max(c, float(cost[y2, x2])) + 1e-4, n, y2, x2))
    iy, ix = ndimage.distance_transform_edt(seg == 0, return_indices=True)[1]; seg = seg[iy, ix]
    return seg[ib, ia] - 1, [int(sd[3]) if sd[3] != "new" else 6000 + pc * 10 + i for i, sd in enumerate(spec["seeds"])]
def big_planes(X, f, tol=0.5, minf=0.08, maxn=6):                  # 덩어리의 평평한 큰 면(넓이의 minf 이상, tol cm 안)과 그 면들이 덮는 비율
    tri = X[f]; ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1); rg = np.random.default_rng(0); pk_ = rg.choice(len(f), 15000, p=ar / ar.sum()); P = tri[pk_].mean(1); NF = np.cross(tri[pk_, 1] - tri[pk_, 0], tri[pk_, 2] - tri[pk_, 0]); NF /= np.linalg.norm(NF, axis=1)[:, None] + 1e-12; left = np.ones(len(P), bool); pls = []; cov = 0.0; c0 = X.mean(0)
    for it in range(maxn):
        idx = np.where(left)[0]
        if len(idx) < minf * len(P): break
        best = (0, None)
        for _ in range(400):
            q = P[idx[rg.choice(len(idx), 3, replace=False)]]; nn = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(nn)
            if l < 1e-6: continue
            nn /= l; inl = (np.abs((P[idx] - q[0]) @ nn) < tol) & (np.abs(NF[idx] @ nn) > 0.85)       # 그 평면과 나란한 삼각형만 (평면이 덩어리를 가로질러 여러 면에 걸치는 가짜 면을 막음)
           
            if inl.sum() > best[0]: best = (inl.sum(), inl)
        if best[0] < minf * len(P): break
        o = P[idx[best[1]]].mean(0); n = np.linalg.svd(P[idx[best[1]]] - o)[2][2]; sgn = float((NF[idx[best[1]]] @ n).mean()); n = (n if sgn > 0 else -n) if abs(sgn) > 0.3 else (n if (o - c0) @ n > 0 else -n);       # 바깥 방향: 그 면의 삼각형들이 보는 쪽 (가운데 점 기준은 길쭉하거나 닫힌 조각에서 틀림)
        inl = (np.abs((P[idx] - o) @ n) < tol) & (np.abs(NF[idx] @ n) > 0.85); pls.append((o, n)); cov += inl.sum() / len(P); left[idx[inl]] = False
    return pls, cov
def height_map(a, b, h, CS=0.4):                                   # 위에서 본 높이 지도 (0.4cm 칸)와 꼭짓점의 칸 번호
    ia = np.floor((a - a.min()) / CS).astype(int) + 4; ib = np.floor((b - b.min()) / CS).astype(int) + 4; hm = np.full((ib.max() + 5, ia.max() + 5), -1.0); np.maximum.at(hm, (ib, ia), h)
    return ndimage.gaussian_filter(ndimage.grey_closing(np.where(hm > -0.5, hm, 0.0), size=3), 1.5), ia, ib
def split_members(Xf, gf, ks, prim, OBg):                          # 사용자가 우리 홀드 여럿과 묶어 둔 덩어리를 그 홀드들대로 쪼갬. Xf: 덩어리를 우리 묶음에 겹쳐 놓은 자리(어느 부분이 어느 홀드인지 보는 데만 씀) → (꼭짓점별 부분 번호, 부분별 자리)
    oth = [k for k in ks if k != prim]
    if any(PAR.get(k, 0) == prim for k in ks):                     # 볼륨 + 그 위 홀드: 볼륨의 평평한 면 밖으로 솟은 덩이를 가까운 홀드로
        pls, cov = big_planes(Xf, gf)
        if cov >= 0.3:
            prot = np.max([(Xf - o) @ n for o, n in pls], 0) > 0.6; e = np.concatenate([gf[:, [0, 1]], gf[:, [1, 2]], gf[:, [2, 0]]]); e = e[prot[e[:, 0]] & prot[e[:, 1]]]
            comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(Xf),) * 2), directed=False)[1]; mo = np.where(np.isin(L, oth) & used)[0]; kt = cKDTree(V[mo]); lab = np.zeros(len(Xf), int); slots = [int(prim)]
            for c in np.unique(comp[prot]):
                m = np.where(prot & (comp == c))[0]
                if len(m) < 60: continue
                d, j = kt.query(Xf[m[::max(1, len(m) // 1500)]])
                if np.median(d) > 6.0: continue                    # 묶음의 어느 홀드와도 안 가까운 덩이는 볼륨 몸통에 둠
                u_, c_ = np.unique(L[mo][j], return_counts=True); k = int(u_[c_.argmax()])
                if k not in slots: slots.append(k)
                lab[m] = slots.index(k)
            return lab, slots
    return np.zeros(len(Xf), int), [int(prim)]                     # 나란히 붙은 홀드 덩어리는 자동으로 안 쪼갬: 통째로 대표 홀드 자리에 (필요하면 extra_pairs.json 의 manual_split)
    (o, n) = OBg; e1, e2 = frame(n); a = (Xf - o) @ e1; b = (Xf - o) @ e2; hs, ia, ib = height_map(a, b, np.clip((Xf - o) @ n, 0, None)); markers = np.zeros(hs.shape, np.int32); CS = 0.4; ker = np.ones((7, 7), np.uint8); a0, b0 = a.min(), b.min()
    for i, k in enumerate(ks):                                     # 나란히 붙은 홀드: 우리 홀드 자리 안쪽의 높은 곳을 씨앗으로, 높이 지도의 골짜기에서 나눔
        tr = V[F[(fl == k) & ((L == k) & used)[F].all(1)]] - o; pts = np.stack([np.floor((tr @ e1 - a0) / CS) + 4, np.floor((tr @ e2 - b0) / CS) + 4], -1).astype(np.int32); mk = np.zeros(hs.shape, np.uint8)
        if len(pts): cv2.fillPoly(mk, list(pts), 1)
        mk = (cv2.erode(mk, ker) > 0) & (hs > 0.3)
        if mk.sum() >= 5: markers[mk & (hs >= 0.6 * hs[mk].max())] = i + 1
    ids = [i for i in range(1, len(ks) + 1) if (markers == i).any()]
    if len(ids) < 2: return np.zeros(len(Xf), int), [int(prim)]
    Hmax = float(hs.max()); seg = ndimage.watershed_ift(np.clip((Hmax - hs) / max(Hmax, 1e-6) * 60000, 0, 60000).astype(np.uint16), markers); n_ = len(ks)
    peak = np.asarray(ndimage.maximum(hs, seg, index=np.arange(1, n_ + 1)), float); area = np.bincount(seg[seg > 0], minlength=n_ + 1); sad = {}; root = list(range(n_ + 1))
    for A, B_, ha, hb in ((seg[:, :-1], seg[:, 1:], hs[:, :-1], hs[:, 1:]), (seg[:-1], seg[1:], hs[:-1], hs[1:])):
        m = (A != B_) & (A > 0) & (B_ > 0)
        for x, y, v in zip(A[m], B_[m], np.minimum(ha[m], hb[m])): kk = (min(x, y), max(x, y)); sad[kk] = max(sad.get(kk, 0.0), float(v))
    def find(x):
        while root[x] != x: x = root[x]
        return x
    for (x, y), sd in sorted(sad.items(), key=lambda t: -t[1]):    # 두 홀드 번호 사이에 골짜기가 없으면(얕으면) 실제로는 한 홀드 → 큰 쪽에 합침
        rx, ry = find(x), find(y)
        if rx != ry and sd >= 0.6 * min(peak[rx - 1], peak[ry - 1]): big_, sm_ = (rx, ry) if area[rx] >= area[ry] else (ry, rx); root[sm_] = big_; area[big_] += area[sm_]; peak[big_ - 1] = max(peak[big_ - 1], peak[sm_ - 1])
    roots = sorted({find(i) for i in ids}, key=lambda r: (ks[r - 1] != prim, -area[r])); slots = [int(ks[r - 1]) for r in roots]; rmap = np.zeros(n_ + 1, int)
    for i in range(1, n_ + 1): rmap[i] = roots.index(find(i)) if find(i) in roots else 0
    return rmap[seg[ib, ia]], slots
def split_free(X, gf, nw):                                         # 우리 3D 에 짝이 없는 덩어리: 높이 지도의 봉우리마다 한 홀드 (사이 골짜기가 깊을 때만) → (꼭짓점별 부분 번호(0 = 가장 큰 부분), 부분 수)
    e1, e2 = frame(nw); h = X @ nw; h = h - np.percentile(h, 2); hs, ia, ib = height_map(X @ e1, X @ e2, np.clip(h, 0, None)); Hmax = float(hs.max())
    if Hmax < 1.0: return None
    mk, n_ = ndimage.label((hs == ndimage.maximum_filter(hs, size=11)) & (hs > max(0.8, 0.3 * Hmax)))
    if n_ < 2: return None
    markers = mk.astype(np.int32); markers[hs <= max(0.3, 0.1 * Hmax)] = -1; seg = ndimage.watershed_ift(np.clip((Hmax - hs) / Hmax * 60000, 0, 60000).astype(np.uint16), markers)
    peak = np.asarray(ndimage.maximum(hs, seg, index=np.arange(1, n_ + 1)), float); area = np.bincount(seg[seg > 0], minlength=n_ + 1); sad = {}; root = list(range(n_ + 1))
    for A, B_, ha, hb in ((seg[:, :-1], seg[:, 1:], hs[:, :-1], hs[:, 1:]), (seg[:-1], seg[1:], hs[:-1], hs[1:])):
        m = (A != B_) & (A > 0) & (B_ > 0)
        for x, y, v in zip(A[m], B_[m], np.minimum(ha[m], hb[m])): kk = (min(x, y), max(x, y)); sad[kk] = max(sad.get(kk, 0.0), float(v))
    def find(x):
        while root[x] != x: x = root[x]
        return x
    for (x, y), sd in sorted(sad.items(), key=lambda t: -t[1]):
        rx, ry = find(x), find(y)
        if rx != ry and sd >= 0.6 * min(peak[rx - 1], peak[ry - 1]): big_, sm_ = (rx, ry) if area[rx] >= area[ry] else (ry, rx); root[sm_] = big_; area[big_] += area[sm_]; peak[big_ - 1] = max(peak[big_ - 1], peak[sm_ - 1])
    roots = sorted({find(i) for i in range(1, n_ + 1)}, key=lambda r: -area[r])
    if len(roots) < 2: return None
    iy, ix = ndimage.distance_transform_edt(seg <= 0, return_indices=True)[1]; segf = seg[iy, ix]; rmap = np.zeros(n_ + 1, int)
    for i in range(1, n_ + 1): rmap[i] = roots.index(find(i))
    return rmap[segf[ib, ia]], len(roots)
def split_volume3d(gv, gf, more=False):                            # 볼륨 + 그 위에 붙은 홀드를 3D 에서 나눔 → (꼭짓점별 부분 번호(0 = 볼륨 몸통), 부분 수) 또는 None
    # 볼륨의 평평한 큰 면들을 찾고(바깥을 보는 방향), 그 면들 밖으로 0.4cm 넘게 솟은 꼭짓점 = 홀드. 메시에서 이어진 덩이마다 한 홀드, 한 덩이에 봉우리가 둘이면(사이가 낮은 봉우리의 60% 아래) 둘로.
    # 정면 높이 지도로 나누면 볼륨 끝·옆에 달린 홀드가 볼륨 면과 겹쳐 같이 잘리므로(11/11 사용자 지적: 오른쪽 벽 조각 21) 볼륨은 이 방법을 먼저 씀.
    tol = float(np.clip(0.012 * np.linalg.norm(gv.max(0) - gv.min(0)), 0.5, 2.0)); pls, cov = big_planes(gv, gf, tol, 0.05, 10)        # 큰 볼륨의 면은 살짝 휘어 있어서 크기에 맞춰 너그럽게 (끝면 같은 작은 면까지 찾거나 면을 골라내는 것도 해 봤으나 다른 조각이 틀어져서 되돌림)
    if cov < 0.3: return None
    d = np.max([(gv - o) @ n for o, n in pls], 0); prot = d > tol + 0.3
    if prot.mean() > 0.5: return None
    E_ = np.unique(np.sort(np.concatenate([gf[:, [0, 1]], gf[:, [1, 2]], gf[:, [2, 0]]]), 1), axis=0); ep = E_[prot[E_[:, 0]] & prot[E_[:, 1]]]; comp = connected_components(coo_matrix((np.ones(len(ep)), (ep[:, 0], ep[:, 1])), shape=(len(gv),) * 2), directed=False)[1]
    adj = coo_matrix((np.ones(2 * len(E_)), (np.concatenate([E_[:, 0], E_[:, 1]]), np.concatenate([E_[:, 1], E_[:, 0]]))), shape=(len(gv),) * 2).tocsr(); lab = np.zeros(len(gv), int); nxt = 1; thr = 0.6 if more else 0.5; ktv = cKDTree(gv)       # 한 덩이 안의 두 봉우리: 사이 고개가 낮은 봉우리의 thr 배보다 낮을 때만 다른 홀드
    cs_, cn_ = np.unique(comp[prot], return_counts=True)
    for c in cs_[np.argsort(-cn_)]:
        m = np.where(prot & (comp == c))[0]
        if len(m) < 150 or d[m].max() < tol + 1.0: continue          # 작거나 낮은 것은 볼륨의 굴곡
        near = np.unique(np.concatenate(ktv.query_ball_point(gv[m[::max(1, len(m) // 400)]], 4.0))).astype(int); ring = near[~prot[near] & (lab[near] == 0)]          # 홀드 밑동을 정확히: 둘레의 볼륨 면에 맞춘 평면에서 0.3cm 넘게 솟은 이웃까지 홀드에 넣음
        if len(ring) >= 20:                                        # (옆 홀드의 솟은 꼭짓점은 넘어가지 않고 밑동 둘레만 넓힘 — 전에는 먼저 처리한 홀드가 옆 홀드를 먹었음)
            ol = gv[ring].mean(0); nl = np.linalg.svd(gv[ring] - ol)[2][2]; nl = nl if ((gv[m] - ol) @ nl).mean() > 0 else -nl; can = np.zeros(len(gv), bool); can[near] = ((gv[near] - ol) @ nl > 0.3) & (lab[near] == 0) & ~prot[near]; inm = np.zeros(len(gv), bool); inm[m] = True; fr_ = list(m)
            while fr_:
                nb_ = np.unique(np.concatenate([adj.indices[adj.indptr[v]:adj.indptr[v + 1]] for v in fr_])); nb_ = nb_[can[nb_] & ~inm[nb_]]; inm[nb_] = True; fr_ = list(nb_)
            m = np.where(inm)[0]
        seg = {}; root = {}; peak = {}                             # 높은 꼭짓점부터 내려가며 봉우리별로 묶음 (두 봉우리가 만나는 고개가 높으면 한 홀드)
        def find(x):
            while root[x] != x: x = root[x]
            return x
        for v in m[np.argsort(-d[m])]:
            nb = {find(seg[u]) for u in adj.indices[adj.indptr[v]:adj.indptr[v + 1]] if u in seg}       # (seg 에는 이 덩이의 꼭짓점만 들어 있음)
            if not nb: seg[v] = v; root[v] = v; peak[v] = d[v]; continue
            nb = sorted(nb, key=lambda r: -peak[r]); seg[v] = nb[0]
            for r in nb[1:]:
                if d[v] >= thr * peak[r]: root[r] = nb[0]
        grp = {}
        for v in m: grp.setdefault(find(seg[v]), []).append(v)
        gs = sorted(grp.values(), key=lambda g: -len(g)); keep = [g for g in gs if len(g) >= 150] or gs[:1]
        if len(keep) < len(gs):                                    # 너무 작은 조각은 가장 가까운 큰 조각에
            kt = cKDTree(gv[np.concatenate(keep)]); own = np.concatenate([np.full(len(g), i) for i, g in enumerate(keep)])
            for g in gs[len(keep):]: keep[int(np.bincount(own[kt.query(gv[g])[1]]).argmax())].extend(g)
        for g in keep: lab[g] = nxt; nxt += 1
    return (lab, nxt) if nxt > 1 else None
def paint_split(pc, gv):                                           # 사용자가 칠하기 화면(paint.html)에서 직접 칠한 부분 번호 → (꼭짓점별 부분 번호(0 = 볼륨 몸통), 부분 수) 또는 None. (11/12 사용자: '엉터리로 할 거면 내가 어떻게 자를지 칠하게 해라')
    f = T_ + f"paint/paint_{pc}.json"
    if not os.path.exists(f): return None
    j = json.load(open(f, encoding="utf-8")); P = np.fromfile(T_ + f"paint/p{pc}.bin", np.float32, 3 * j["nv"]).reshape(-1, 3).astype(float); lb = np.frombuffer(j["labels"].encode("ascii"), np.uint8).astype(int) - 48; dd, ii = cKDTree(P).query(gv)
    if len(lb) != j["nv"] or np.median(dd) > 0.05: print(f"  칠한 자료가 조각 {pc} 와 안 맞음 (거리 {np.median(dd):.2f}) → 안 씀", flush=True); return None
    l0 = lb[ii].copy()
    if 0 < (l0 == 0).sum() < 0.01 * len(l0): m0 = l0 == 0; l0[m0] = l0[~m0][cKDTree(gv[~m0]).query(gv[m0])[1]]          # 회색 부스러기는 가장 가까운 부분에
    if not (l0 == 0).any(): l0[l0 == np.bincount(l0).argmax()] = 0                                                       # 회색이 없으면 가장 큰 부분 = 몸통(원래 번호)
    ks_ = sorted([k for k in np.unique(l0) if k > 0], key=lambda k: -(l0 == k).sum()); lab = np.zeros(len(gv), int)
    for i, k in enumerate(ks_): lab[l0 == k] = i + 1
    print(f"  조각 {pc}: 칠한 대로 자름 → 부분 {len(ks_) + 1}", flush=True); return lab, len(ks_) + 1
def split_crease(gv, gf, si, gmem, more=False, vol3d=False):                    # more: 사용자가 '별개 홀드'라고 한 조각 → 얕은 골에서도 나누고, 한 덩이 안의 봉우리 둘도 나눔                                # 붙어 있는 홀드 떼기 → (꼭짓점별 부분 번호(0 = 가장 큰 부분 또는 볼륨 몸통), 부분 수)
    # 벽에서 잰 높이 지도(0.3cm 칸)에서 오목하게 접힌 선(골)을 찾고, 골로 갈라진 덩이 가운데 '확실히 다른 홀드'만 나눈다:
    #  ① 큰 조각(900cm² 이상) 위에 얹힌 솟은 덩이(45cm² 이상)  ② 작은 조각에서는 닫힌 골로 둘러싸인 큰 덩이(100cm² 이상)  ③ 나란히 붙은 덩이는 사이 골이 깊을 때만(골 높이가 낮은 쪽 꼭대기의 45% 이하) 또는 가는 다리로만 이어졌을 때
    # 홀드 하나의 홈·턱·로고는 골이 얕거나 작아서 안 나뉜다. (봉우리나 '가까운 우리 홀드'로 나누는 방법은 엉뚱하게 쪼개져서 버림)
    if vol3d:                                                      # 지정한 볼륨만 3D 로 (볼륨 몸통과 그 위 홀드). 크기만 보고 자동으로 쓰면 볼륨이 아닌 큰 홀드까지 조각남
        r3 = split_volume3d(gv, gf, more)
        if r3: return r3
    CS = 0.3; og, ng = glb_base(gv, gf, si, gmem); e1, e2 = frame(ng); a = (gv - og) @ e1; b = (gv - og) @ e2; h = np.clip((gv - og) @ ng, 0, None)
    tri = gv[gf] - og; ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1); rg = np.random.default_rng(0); pk = rg.choice(len(gf), 120000, p=ar / ar.sum()); r1 = np.sqrt(rg.random(len(pk))); r2 = rg.random(len(pk))
    S = (1 - r1)[:, None] * tri[pk, 0] + (r1 * (1 - r2))[:, None] * tri[pk, 1] + (r1 * r2)[:, None] * tri[pk, 2]; sa, sb, sh = S @ e1, S @ e2, np.clip(S @ ng, 0, None)
    a0, b0 = min(a.min(), sa.min()), min(b.min(), sb.min()); ia = np.floor((a - a0) / CS).astype(int) + 4; ib = np.floor((b - b0) / CS).astype(int) + 4; W_, H_ = int((max(a.max(), sa.max()) - a0) / CS) + 9, int((max(b.max(), sb.max()) - b0) / CS) + 9
    ja = np.floor((sa - a0) / CS).astype(int) + 4; jb = np.floor((sb - b0) / CS).astype(int) + 4; hm = np.full((H_, W_), -1.0); np.maximum.at(hm, (jb, ja), sh); np.maximum.at(hm, (ib, ia), h); fg = ndimage.binary_closing(hm > 0.3, iterations=2); hm = ndimage.grey_closing(np.where(hm > -0.5, hm, 0.0), size=3)
    hs = ndimage.gaussian_filter(hm, 1.5); gy, gx = np.gradient(hs, CS); hyy, hyx = np.gradient(gy, CS); hxy, hxx = np.gradient(gx, CS); val = 0.5 * (hxx + hyy) + np.sqrt((0.5 * (hxx - hyy)) ** 2 + hxy ** 2)        # 골 세기 (1/cm)
    lo, nl = ndimage.label((val > 0.22) & fg, structure=np.ones((3, 3))); keep = np.zeros(nl + 1, bool); keep[np.unique(lo[(val > 0.6) & fg])] = True; keep[0] = False; C = keep[lo]         # 뚜렷한 골에 이어진 약한 골까지
    reg, n = ndimage.label(~(ndimage.binary_dilation(C, iterations=1) | ~fg)); none = (np.zeros(len(gv), int), 1)
    if n < 2: return none
    area = np.bincount(reg.ravel(), minlength=n + 1) * CS * CS; iy, ix = ndimage.distance_transform_edt(reg == 0, return_indices=True)[1]; near = reg[iy, ix]; nf = np.where(fg, near, 0); tot = float(fg.sum() * CS * CS); big = tot >= 900
    ok = np.zeros(n + 1, bool); top = np.zeros(n + 1); encl = np.zeros(n + 1, bool)
    for i in range(1, n + 1):                                      # 솟은 덩이인가: 높은 쪽 절반의 평균이 둘레 골보다 0.8cm 넘게 높음
        if area[i] < 10: continue
        m = reg == i; rr = ndimage.binary_dilation(m, iterations=3) & C; t = hs[m]; top[i] = t[t >= np.median(t)].mean(); ok[i] = rr.sum() < 5 or top[i] - np.median(hs[rr]) >= 0.8
        mm = nf == i; edge = mm & ~ndimage.binary_erosion(mm); encl[i] = (edge & ndimage.binary_dilation(~fg, iterations=1)).sum() < 0.3 * max(edge.sum(), 1)          # 둘레의 30% 미만만 바깥과 닿음 = 다른 홀드 위에 얹힘
    body = np.zeros(n + 1, bool)
    if big:                                                        # 큰 조각: 평평한 큰 면에 붙은 부분들은 한 몸통(볼륨)
        pls, cov = big_planes(gv - og, gf)
        if cov >= 0.3:
            onp = np.min([np.abs((S - o_) @ n_) for o_, n_ in pls], 0) < 0.6; cnt = np.zeros((H_, W_)); hit = np.zeros((H_, W_)); np.add.at(cnt, (jb, ja), 1); np.add.at(hit, (jb, ja), onp); frac = np.where(cnt > 0, hit / np.maximum(cnt, 1), 0)
            for i in range(1, n + 1):
                if ok[i]: body[i] = frac[reg == i].mean() > 0.7
            if area[body].sum() < 0.55 * area[ok].sum(): body[:] = False
    cnd = [i for i in range(1, n + 1) if ok[i] and not body[i]]; root = list(range(n + 1))
    def find(x):
        while root[x] != x: x = root[x]
        return x
    vals = {}; cs_ = set(cnd)
    for A, B_, ha, hb in ((nf[:, :-1], nf[:, 1:], hs[:, :-1], hs[:, 1:]), (nf[:-1], nf[1:], hs[:-1], hs[1:])):       # 맞닿은 두 덩이의 경계(골 한가운데) 높이
        m = (A != B_) & (A > 0) & (B_ > 0)
        for x, y, v in zip(A[m], B_[m], np.minimum(ha[m], hb[m])):
            if x in cs_ and y in cs_: vals.setdefault((min(x, y), max(x, y)), []).append(float(v))
    for ratio, i, j in sorted([(float(np.median(v)) / max(min(top[i], top[j]), 1e-6), i, j) for (i, j), v in vals.items() if len(v) >= 4], reverse=True):
        if ratio > 0.45 and not (more or body.any() or encl[i] or encl[j]): ri, rj = find(i), find(j); root[max(ri, rj)] = min(ri, rj)        # 골이 얕으면 한 홀드의 홈 → 합침 (볼륨 위 홀드·둘러싸인 덩이는 그대로)
    groups = {}
    for i in cnd: groups.setdefault(find(i), []).append(i)
    parts = []
    for g in groups.values():                                      # 너무 작은 것은 홀드로 안 침 (로고·작은 굴곡)
        ag = sum(area[i] for i in g); en = all(encl[i] for i in g); need = (45 if big else 100) if (en or body.any()) else 30
        if ag >= need: parts.append((ag, g))
    parts.sort(key=lambda t: -t[0]); lab = np.zeros((H_, W_), int); nxt = 1
    if body.any(): lab[np.isin(near, np.where(body)[0])] = 1; nxt = 2
    for ag, g in parts: lab[np.isin(near, g)] = nxt; nxt += 1
    if more:                                                       # 한 덩이 안에 봉우리가 둘 이상이면(사이가 봉우리 높이의 75% 아래로 내려감) 봉우리마다 따로
        import heapq
        if nxt == 1: lab[fg & (lab == 0)] = 1; nxt = 2
        for p_ in range(2 if body.any() else 1, nxt):
            m = lab == p_; ring = ndimage.binary_dilation(m, iterations=2) & ~m & fg; r = np.where(m, hs - (np.median(hs[ring]) if ring.sum() >= 5 else hs[m].min()), -1.0)
            pk, npk = ndimage.label((r == ndimage.maximum_filter(r, size=9)) & m & (r > 0.5 * r.max()))
            if npk < 2: continue
            seg = pk.copy(); heap = [(-float(r[y, x]), int(y), int(x)) for y, x in zip(*np.nonzero(pk))]; heapq.heapify(heap)
            while heap:
                c_, y, x = heapq.heappop(heap); l_ = seg[y, x]
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    y2, x2 = y + dy, x + dx
                    if 0 <= y2 < H_ and 0 <= x2 < W_ and m[y2, x2] and seg[y2, x2] == 0: seg[y2, x2] = l_; heapq.heappush(heap, (max(c_, -float(r[y2, x2])), y2, x2))
            peak = np.asarray(ndimage.maximum(r, seg, index=np.arange(1, npk + 1)), float); sad = {}; rt = list(range(npk + 1))
            for A, B_, ra, rb in ((seg[:, :-1], seg[:, 1:], r[:, :-1], r[:, 1:]), (seg[:-1], seg[1:], r[:-1], r[1:])):
                mm = (A != B_) & (A > 0) & (B_ > 0)
                for x, y, v in zip(A[mm], B_[mm], np.minimum(ra[mm], rb[mm])): kk = (min(x, y), max(x, y)); sad[kk] = max(sad.get(kk, -9.0), float(v))
            def fd(x):
                while rt[x] != x: x = rt[x]
                return x
            for (x, y), sd in sorted(sad.items(), key=lambda t: -t[1]):
                if sd >= 0.75 * min(peak[x - 1], peak[y - 1]): rx, ry = fd(x), fd(y); rt[max(rx, ry)] = min(rx, ry)
            subs = sorted({fd(i) for i in range(1, npk + 1)}, key=lambda q: -sum((seg == i).sum() for i in range(1, npk + 1) if fd(i) == q))
            for q in subs[1:]: lab[np.isin(seg, [i for i in range(1, npk + 1) if fd(i) == q])] = nxt; nxt += 1
    if nxt <= 2: return none
    iy, ix = ndimage.distance_transform_edt(lab == 0, return_indices=True)[1]; return lab[iy, ix][ib, ia] - 1, nxt - 1
def cap_holes(abh, f):                                             # 조각에 뚫린 구멍(다른 홀드가 앉아 있던 자리 등)을 메움: 가장 큰 테두리(밑동)만 남기고 나머지 테두리는 가운데 점에서 부채꼴로 막음
    be = bnd(f); nxt = {}
    for u_, v_ in be: nxt.setdefault(int(u_), []).append(int(v_))
    loops = []
    for u0 in list(nxt):
        while nxt.get(u0):
            lp = [u0]; cur = nxt[u0].pop()
            while cur != u0 and nxt.get(cur) and len(lp) < 200000: lp.append(cur); cur = nxt[cur].pop()
            if cur == u0 and len(lp) >= 3: loops.append(lp)
    if len(loops) < 2: return abh, f
    size = [float(np.linalg.norm(abh[lp].max(0) - abh[lp].min(0))) for lp in loops]; keep = int(np.argmax(size)); nv_ = [abh]; nf_ = [f]; n0 = len(abh)
    for i, lp in enumerate(loops):
        if i == keep: continue
        lp = np.array(lp); nv_.append(abh[lp].mean(0)[None]); nf_.append(np.stack([np.roll(lp, -1), lp, np.full(len(lp), n0)], 1)); n0 += 1
    return np.concatenate(nv_), np.concatenate(nf_)
VPL = {}; MIG = []; VLAB = {si: np.zeros(len(GI[si]), np.uint16) for si in range(len(SRC))}; nsplit = 0; PREVLAB = {}
for si_, (nm_, base_, key_) in enumerate(SRC):                      # 전에 만든 자료의 꼭짓점별 자리 번호 (새로 나눈 부분이 같은 자리면 같은 번호를 쓰게 → 넣어 둔 홀드·손 조정·색이 안 바뀜)
    fn_ = O_ + "glb" + key_
    if os.path.exists(fn_ + ".json"):
        j_ = json.load(open(fn_ + ".json"))
        if j_["n"] == len(GI[si_]): PREVLAB[si_] = np.frombuffer(open(fn_ + ".bin", "rb").read(), np.uint16, j_["n"], j_["n"] * 12 + j_["m"] * 12 + j_["n"] * 3 + (j_["n"] * 3) % 2).copy()
for u in UNITS:
    si, key, pcs, grp, gv, gf, cr = u[:7]
    if cr is None or (ONLY and not (set(pcs) & ONLY)): continue
    R, cb, t, nw = cr; X1 = (gv - cb) @ R.T + cb + t; ks = [k for k in grp["ks"] if (fl == k).sum() >= 4] if grp else []; prim = (grp.get("prim") or max(ks, key=lambda k: NV[k])) if ks else None; old = int(prim) if prim else 5000 + pcs[0]
    lab = np.zeros(len(gv), int); slots = [old]
    if len(pcs) == 1 and str(pcs[0]) in MANUAL:                    # 손으로 정한 쪼개기
        gm_ = np.zeros(len(GX), bool); gm_[np.unique(GF[np.isin(gfp, pcs) & (gfs == si)])] = True; lab, slots = manual_split(gv, gf, si, gm_, MANUAL[str(pcs[0])], pcs[0])
    elif len(ks) > 1:                                              # 사용자가 우리 홀드 여럿과 묶어 둔 덩어리 → 그 홀드들대로 쪼갬
        msel = np.isin(L, ks) & used; ov_i = np.where(msel)[0]; OBg = base_of(V[ov_i], kt_all, V[ui], msel[ui], L[ui], parent_lab(msel)); omap = -np.ones(len(V), int); omap[ov_i] = np.arange(len(ov_i)); gm_ = np.zeros(len(GX), bool); gm_[np.unique(GF[np.isin(gfp, pcs) & (gfs == si)])] = True
        abh1, _, _ = fit(gv, gf, V[ov_i], omap[F[np.isin(fl, ks) & msel[F].all(1)]], OBg, glb_base(gv, gf, si, gm_)); og_, ng_ = OBg; g1_, g2_ = frame(ng_); lab, slots = split_members(og_ + abh1[:, :1] * g1_ + abh1[:, 1:2] * g2_ + abh1[:, 2:] * ng_, gf, ks, prim, OBg)
    elif pcs[0] in SPLIT_FREE:                                     # 따로 지정한 조각 → 봉우리로 쪼갬 (가장 큰 부분이 원래 자리, 나머지는 새 자리 6000+조각×10+번호)
        r_ = split_free(X1, gf, nw)
        if r_: lab = r_[0]; slots = [old] + [6000 + pcs[0] * 10 + j for j in range(1, r_[1])]
    if len(slots) == 1 and not (len(pcs) == 1 and str(pcs[0]) in MANUAL):       # 손으로도 볼륨 방식으로도 안 나뉜 조각 → 골로 나눠 봄
        gm_ = np.zeros(len(GX), bool); gm_[np.unique(GF[np.isin(gfp, pcs) & (gfs == si)])] = True; lab, np_ = (paint_split(pcs[0], gv) if len(pcs) == 1 else None) or split_crease(gv, gf, si, gm_, more=bool(set(pcs) & SPLIT_MORE), vol3d=bool(set(pcs) & VOL3D)); slots = [old] + [None] * (np_ - 1)
        if np_ > 1 and len(ks) > 1:                                # 사용자가 우리 홀드 여럿과 묶어 둔 조각: 부분마다 가장 가까운 묶음 홀드 자리로 (우리 묶음에 겹쳐 놓고 봄)
            msel = np.isin(L, ks) & used; ov_i = np.where(msel)[0]; OBg = base_of(V[ov_i], kt_all, V[ui], msel[ui], L[ui], parent_lab(msel)); omap = -np.ones(len(V), int); omap[ov_i] = np.arange(len(ov_i))
            abh1, _, _ = fit(gv, gf, V[ov_i], omap[F[np.isin(fl, ks) & msel[F].all(1)]], OBg, glb_base(gv, gf, si, gm_)); og_, ng_ = OBg; g1_, g2_ = frame(ng_); Xf = og_ + abh1[:, :1] * g1_ + abh1[:, 1:2] * g2_ + abh1[:, 2:] * ng_; kt_m = cKDTree(V[ov_i]); slots = [None] * np_
            for i in np.argsort(-np.bincount(lab, minlength=np_)):
                m_ = np.where(lab == i)[0]; d_, j_ = kt_m.query(Xf[m_[::max(1, len(m_) // 1500)]]); u_, c_ = np.unique(L[ov_i][j_], return_counts=True); k_ = int(u_[c_.argmax()])
                if np.median(d_) <= 8.0 and k_ not in slots: slots[i] = k_
            if old not in slots: slots[[i for i in np.argsort(-np.bincount(lab, minlength=np_)) if slots[i] is None][0] if None in slots else 0] = old
        if si in PREVLAB and None in slots:                        # 전에 쓰던 부분 번호 물려받기
            pl_ = PREVLAB[si][np.searchsorted(GI[si], np.unique(GF[np.isin(gfp, pcs) & (gfs == si)]))]
            for i in np.argsort(-np.bincount(lab, minlength=len(slots))):
                if slots[i] is None:
                    u_, c_ = np.unique(pl_[lab == i], return_counts=True); ok_ = [(c, int(u)) for u, c in zip(u_, c_) if 6000 + pcs[0] * 10 < u < 6000 + pcs[0] * 10 + 10 and int(u) not in slots and c >= 0.3 * (lab == i).sum()]
                    if ok_: slots[i] = max(ok_)[1]
        j_ = 0
        for i in range(len(slots)):
            if slots[i] is None:
                j_ += 1
                while 6000 + pcs[0] * 10 + j_ in slots: j_ += 1
                slots[i] = 6000 + pcs[0] * 10 + j_
    if len(slots) == 1: slots = [old]; lab = np.zeros(len(gv), int)   # 안 쪼개졌으면 반드시 원래 자리에
    nparts = len(slots); fpart = np.sort(lab[gf], 1)[:, 1]
    gvi = np.unique(GF[np.isin(gfp, pcs) & (gfs == si)]); VLAB[si][np.searchsorted(GI[si], gvi)] = np.array(slots, np.uint16)[lab]
    if nparts > 1: nsplit += 1; MIG.append(dict(id=f"{old}{key}", prim=old, key=key, parts=[sl for sl in slots if sl != old])); GINFO.append(("쪼갬", [HM[k]["hold_id"] for k in ks], pcs, key, "→", [HM[sl]["hold_id"] if sl in HM else sl for sl in slots]))
    for i in range(nparts):
        fs = gf[fpart == i]
        if len(fs) < 20: continue
        vi = np.unique(fs); vm = -np.ones(len(gv), int); vm[vi] = np.arange(len(vi)); Xp = X1[vi]; sl = slots[i]
        if sl in HM: (o, n), ki, kf = hold_frame(sl)
        else: c = Xp.mean(0); n = nw; o = c + np.percentile((Xp - c) @ n, 2) * n
        e1, e2 = frame(n); ab_, f_ = cap_holes(np.stack([(Xp - o) @ e1, (Xp - o) @ e2, (Xp - o) @ n], 1), vm[fs])
        if sl in HM:
            if nparts == 1 or key not in cand.get(sl, {}): cand.setdefault(sl, {})[key] = (*close_rim(ab_, f_), 0.0)
        else: VPL[sl] = (key, pcs[0], o, n, ab_, f_)
PAL = dict(red=[200, 52, 48], black=[66, 66, 70], gray=[128, 128, 132], yellow=[236, 196, 60], orange=[236, 140, 50], green=[98, 150, 80], blue=[62, 104, 188], mint=[120, 200, 190], pink=[236, 140, 170], white=[232, 232, 226])
PROBN = {(q.get("id") or q.get("problem_id")): (q.get("name") or "") for q in J.get("problems", [])}
def hold_rgb(k):                                                   # 홀드 색: 문제에 든 홀드는 그 문제 색(검정·빨강), 아니면 색 이름대로 (꼭짓점 색 평균은 바래 보여서 안 씀)
    hm = HM.get(k, {}); pn = " ".join(PROBN.get(q, "") for q in (hm.get("problem_ids") or []))
    return PAL["black"] if "검정" in pn else PAL["red"] if "빨강" in pn else PAL.get(hm.get("color")) or np.round(C[(L == k) & used].mean(0)).astype(int).tolist()
print(f"  받은 조각 {len(UNITS)}개 중 {nsplit}개를 홀드별로 쪼갬")
if ONLY:                                                           # ---- 지정한 조각만 고쳐 넣기: 그 조각의 부분들을 cand_v/f/c.bin 끝에 붙이고 cand.json·glb bin 의 해당 부분만 바꿈
    CDj = json.load(open(O_ + "cand.json", encoding="utf-8")); Hd = {h["k"]: h for h in CDj["holds"]}; nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12; fv = open(O_ + "cand_v.bin", "ab"); ff = open(O_ + "cand_f.bin", "ab"); fc = open(O_ + "cand_c.bin", "ab")
    def put(sl, key, abh, f, o, n, name=None):
        global nv0, nf0
        fv.write(abh.astype(np.float32).tobytes()); ff.write(f.astype(np.uint32).tobytes()); fc.write(np.zeros((len(abh), 3), np.uint8).tobytes()); ent = dict(v0=nv0, nv=len(abh), f0=nf0, nf=len(f), h0=0, iou=0.0); nv0 += len(abh); nf0 += len(f)
        if sl in Hd:
            Hd[sl]["cands"][key] = ent
            if Hd[sl].get("virtual") and o is not None: e1, e2 = frame(n); Hd[sl].update(o=np.round(o, 3).tolist(), e1=np.round(e1, 5).tolist(), e2=np.round(e2, 5).tolist(), n=np.round(n, 5).tolist())      # 번호를 물려받은 부분도 기준점은 새 모양 것으로 (11/12: 예전 기준점을 그대로 둬서 다시 자른 볼륨·홀드가 제각각 밀려 있었음)
        else: e1, e2 = frame(n); Hd[sl] = dict(k=int(sl), id=name, virtual=True, auto=None, src=None, problems=[], rgb=[150, 150, 150], o=np.round(o, 3).tolist(), e1=np.round(e1, 5).tolist(), e2=np.round(e2, 5).tolist(), n=np.round(n, 5).tolist(), grid=dict(a0=0.0, b0=0.0, step=STEP, w=1, h=1), cands={key: ent}, default=None, unit=None, base=0, skirt=[0, 0], keep=False); CDj["holds"].append(Hd[sl])
    old_slots = {}
    for si in range(len(SRC)):                                     # 그 조각이 전에 쓰던 자리의 모양은 지움 (부분 수가 줄어든 경우 남지 않게)
        fn = O_ + "glb" + SRC[si][2]; j = json.load(open(fn + ".json")); ol = j["n"] * 12 + j["m"] * 12 + j["n"] * 3 + (j["n"] * 3) % 2; labo = np.frombuffer(open(fn + ".bin", "rb").read(), np.uint16, j["n"], ol); sel = np.isin(GP[GI[si]], list(ONLY))
        for sl in np.unique(labo[sel]):
            if sl and int(sl) in Hd: Hd[int(sl)]["cands"].pop(SRC[si][2], None)
    for sl, cs in cand.items():
        for key, (abh, f, _) in cs.items(): put(int(sl), key, abh, f, fr[sl][0][0] if sl in fr else None, fr[sl][0][1] if sl in fr else None)
    for vk, (key, pc, o, n, abh, gf_) in VPL.items(): ab2, f2 = close_rim(abh, gf_); put(int(vk), key, ab2, f2, o, n, ("왼쪽 벽 조각 " + str(pc) if key == "L" else "오른쪽 벽 조각 " + str(pc - 100)) + ("" if vk < 6000 else " (" + str(vk % 10 + 1) + ")"))
    fv.close(); ff.close(); fc.close(); ids = {m_["id"] for m_ in MIG}; stamp = "#" + str(nv0)
    CDj["migrate"] = [m_ for m_ in CDj.get("migrate", []) if m_["id"].split("#")[0] not in ids] + [dict(m_, id=m_["id"] + stamp) for m_ in MIG]; CDj["holds"] = [h for h in CDj["holds"] if h["cands"]]; json.dump(CDj, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False)
    for si, (nm, base, key) in enumerate(SRC):
        fn = O_ + "glb" + key; j = json.load(open(fn + ".json")); buf = bytearray(open(fn + ".bin", "rb").read()); oc = j["n"] * 12 + j["m"] * 12; ol = oc + j["n"] * 3 + (j["n"] * 3) % 2; col = np.frombuffer(buf, np.uint8, j["n"] * 3, oc).reshape(-1, 3); lab_ = np.frombuffer(buf, np.uint16, j["n"], ol); sel = np.isin(GP[GI[si]], list(ONLY))
        if not sel.any(): continue
        lab_[sel] = VLAB[si][sel]
        for sl in np.unique(VLAB[si][sel]):
            if sl: col[sel & (VLAB[si] == sl)] = hold_rgb(int(sl)) if int(sl) in HM else [172, 172, 172]
        open(fn + ".bin", "wb").write(bytes(buf))
    print("  지정한 조각만 고쳐 넣음:", sorted(ONLY), "→", [(m_["prim"] if m_["prim"] not in HM else HM[m_["prim"]]["hold_id"], [HM[x]["hold_id"] if x in HM else x for x in m_["parts"]]) for m_ in MIG]); raise SystemExit
for k in sorted(PK): hold_frame(k); cand.setdefault(k, {})          # 짝 없는 우리 홀드도 전부 (우리 모양으로 고를 수 있게)
ALLK = sorted(cand)
def default_src(k): return "O" if not cand[k] else ("L" if "L" in cand[k] else "R")                                          # 손으로 고친 홀드·짝 없는 홀드만 우리 모양, 나머지는 받은 홀드를 통째로
DEF = {k: default_src(k) for k in ALLK}; DEF.update({int(g["prim"]): g["default"] for g in EXTRA if g.get("default") and g["default"] in cand.get(g.get("prim"), {})}); pmask = np.isin(L, ALLK) & used


def o_piece(k):                                                    # 우리 모양 조각: 홀드 + 둘레 한 줄(벽과 이어지는 면) + 그 위에 얹힌 홀드 자리(바닥으로 펴서 구멍을 메움)
    kid = KIDS.get(k, []); mem = np.isin(L, [k] + kid) & used; other = pmask & ~mem & (L != PAR.get(k, 0)); keep = mem[F].any(1) & (~other[F].any(1) | np.isin(fl, [k] + kid)); P = V.copy(); mine = np.where((L == k) & used)[0]
    for c in kid:
        if c not in fr: continue                                   # 짝 없는 얹힌 홀드는 볼륨의 일부로 그대로 둠
        (oc, nc_), ci, _ = fr[c]; P[ci] -= ((P[ci] - oc) @ nc_)[:, None] * nc_
        if False:                                                  # (끔) 얹힌 홀드 둘레의 볼륨 면은 우리 것 그대로 둠 — 무엇을 올릴지는 사용자가 고르므로
            d = cKDTree(V[ci]).query(V[mine])[0]; s_ = mine[d < SKIRT]; hs = (P[s_] - oc) @ nc_; P[s_] -= (np.clip(hs, 0, None) * (1 - sstep(d[d < SKIRT])))[:, None] * nc_
    vi = np.unique(F[keep]); vm = -np.ones(len(V), int); vm[vi] = np.arange(len(vi)); (o, n) = fr[k][0]; e1, e2 = frame(n); top = k
    for _ in range(4):
        if PAR.get(top, 0) in fr: top = PAR[top]
    ot = fr[top][0][0]; Pv = P[vi] + np.array([0.0, 0.0, float(wall_eval(ot[None, :2])[0][0] - ot[2])])                                         # 깨끗한 벽 위에 앉도록 깊이만 옮김 (볼륨 위 홀드는 볼륨과 같이)
    abh, f = close_rim(np.stack([(Pv - o) @ e1, (Pv - o) @ e2, (Pv - o) @ n], 1), vm[F[keep]]); tint = np.zeros((len(abh), 3), np.uint8)
    for c in kid:
        if c not in fr: tint[:len(vi)][L[vi] == c] = np.clip(np.round(C[(L == c) & used].mean(0)), 1, 255)                                       # 짝 없는 얹힌 홀드: 조각 안에서 제 색을 지킴
    TINT[k] = tint; return abh, f


TINT = {}
for k in ALLK: cand[k]["O"] = (*o_piece(k), 1.0)
for fn in sorted(os.listdir(T_ + "modeled")) if os.path.isdir(T_ + "modeled") else []:               # 새로 만든 모양 (model_hold.py) → 그 홀드의 'M' 후보. 우리 모양과 같은 만큼 깊이를 옮겨 깨끗한 벽에 앉힘
    if not fn.endswith(".npz"): continue
    Z = np.load(T_ + "modeled/" + fn); k = int(Z["k"])
    if k not in fr or fr[k][1] is None: continue
    (o, n) = fr[k][0]; e1, e2 = frame(n); top = k
    for _ in range(4):
        if PAR.get(top, 0) in fr: top = PAR[top]
    ot = fr[top][0][0]; X = Z["V"].astype(float) + np.array([0.0, 0.0, float(wall_eval(ot[None, :2])[0][0] - ot[2])]); abm = np.stack([(X - o) @ e1, (X - o) @ e2, (X - o) @ n], 1)
    for key in ("L", "R"):                                         # 그 자리에 받은 홀드가 있으면 그 홀드가 놓인 자리로 옮겨 둠
        if key in cand[k]: g_ = cand[k][key][0]; abm[:, :2] += g_[g_[:, 2] > 0.3][:, :2].mean(0) - abm[abm[:, 2] > 0.3][:, :2].mean(0); break
    cand[k]["M"] = (abm, Z["F"].astype(int), 1.0)
# ---- 최종본의 벽: 벽 각도는 우리 것 그대로. 조각으로 따로 그리는 홀드 자리(얹힌 홀드 포함)는 그 바닥 평면으로 펴고, 둘레 벽의 솟은 자락은 받은 모양을 쓸 때만 폄
VB, FB, HB, CB, holds = [], [], [], [], []; Vflat = V.copy(); Lb = L.copy(); nv = nf = nh = 0; sk_own = -np.ones(len(V), int); sk_d = np.full(len(V), 1e9); MEM = {}
for k in ALLK:
    if PAR.get(k, 0) in cand: continue                             # 볼륨 위에 얹힌 홀드: 볼륨과 함께 처리됨
    (o, n), ki, kf = fr[k]; mem = np.isin(L, [k] + KIDS.get(k, [])) & used; mi = np.where(mem)[0]; bl = PAR.get(k, 0); MEM[k] = mi
    Vflat[mi] = V[mi] - ((V[mi] - o) @ n)[:, None] * n; Lb[mi] = bl
    sk = ui[np.unique(np.concatenate(kt_all.query_ball_point(V[mi][::max(1, len(mi) // 600)], SKIRT + 1.0))).astype(int)]; sk = sk[np.isin(L[sk], [0, bl]) & ~mem[sk]]
    if len(sk): d = cKDTree(V[mi]).query(V[sk])[0]; up = (d < SKIRT) & (d < sk_d[sk]); sk_d[sk[up]] = d[up]; sk_own[sk[up]] = k
    e1, e2 = frame(n)
    for key in "LR":                                               # 받은 홀드가 우리 윤곽 밖으로 나간 자리의 벽도 완전히 폄 (홀드 위로 벽이 솟지 않게)
        if key not in cand[k]: continue
        ab = cand[k][key][0]; ab = ab[ab[:, 2] > 0.3][:, :2]
        if len(ab) < 10: continue
        cc = o + ab.mean(0)[0] * e1 + ab.mean(0)[1] * e2; nr = ui[np.array(kt_all.query_ball_point(cc, float(np.linalg.norm(ab - ab.mean(0), axis=1).max()) + 2.0), int)]; nr = nr[np.isin(L[nr], [0, bl]) & ~mem[nr] & (sk_d[nr] > 0)]
        if not len(nr): continue
        q = V[nr] - o; under = (cKDTree(ab[::max(1, len(ab) // 20000)]).query(np.stack([q @ e1, q @ e2], 1))[0] < 1.0) & (np.abs(q @ n) < 12); sk_d[nr[under]] = 0.0; sk_own[nr[under]] = k
SI, SP, SKR = [], [], {}; ns = 0
for k in ALLK:
    idx = np.where(sk_own == k)[0]
    if not len(idx): continue
    (o, n) = fr[k][0]; hs = (V[idx] - o) @ n; Vflat[idx] = V[idx] - (np.clip(hs, 0, None) * (1 - sstep(sk_d[idx])))[:, None] * n; SI.append(idx); SP.append(V[idx]); SKR[k] = [ns, len(idx)]; ns += len(idx)
# ---- 짝 없는 받은 조각 (5000+조각 번호): 넣으면 그 밑의 벽을 펴고, 안 넣으면 벽은 그대로
VIRT = {}
for vk, (key, pc, o, n, abh, gf) in VPL.items():
    e1, e2 = frame(n); cand[vk] = {key: (*close_rim(abh, gf), 0.0)}; fr[vk] = ((o, n), None, None); VIRT[vk] = (key, pc); ab = abh[abh[:, 2] > 0.3][:, :2]
    if len(ab) < 10: continue
    nb = wi[np.array(kt_w2.query_ball_point(o[:2], float(np.linalg.norm(ab, axis=1).max()) + 4.0), int)]; q = V[nb] - o
    idx = nb[(sk_own[nb] < 0) & (cKDTree(ab[::max(1, len(ab) // 20000)]).query(np.stack([q @ e1, q @ e2], 1))[0] < 1.0) & (np.abs(q @ n) < 12)] if len(nb) else nb
    if len(idx): sk_own[idx] = vk; Vflat[idx] = V[idx] - np.clip((V[idx] - o) @ n, 0, None)[:, None] * n; SI.append(idx); SP.append(V[idx]); SKR[vk] = [ns, len(idx)]; ns += len(idx)
SI, SP, SKR = [], [], {}                                           # 벽을 깨끗한 판으로 새로 만들므로 홀드 둘레 벽 자락은 더 쓰지 않음
AUTOF = {k: (DEF[k] if DEF.get(k) in ("L", "R") else None) for k in ALLK}                                # '자동으로 채우기' 단추가 쓰는 값: 짝 있는 홀드는 받은 것
for k in ALLK + sorted(VIRT):
    cs = cand[k]; OB, ki, kf = fr[k]; o, n = OB; e1, e2 = frame(n); allab = np.concatenate([c[0][:, :2] for c in cs.values()]); a0, b0 = np.floor(allab.min(0) / STEP) * STEP - 2 * STEP; w, h = (np.ceil((allab.max(0) - [a0, b0]) / STEP).astype(int) + 3).tolist(); ent = {}
    for key, (abh, f, iou) in cs.items():
        g = np.zeros(1, np.float32); ent[key] = dict(v0=nv, nv=len(abh), f0=nf, nf=len(f), h0=nh, iou=round(iou, 2)); VB.append(abh.astype(np.float32)); FB.append(f.astype(np.uint32)); HB.append(g.ravel()); CB.append(TINT[k] if key == "O" else GTINT.get((k, key), np.zeros((len(abh), 3), np.uint8))); nv += len(abh); nf += len(f); nh += 1
    hm = HM.get(k, {}); vq = VIRT.get(k); rgb_k = hold_rgb(k) if vq is None else [150, 150, 150]
    holds.append(dict(k=int(k), id=hm.get("hold_id", f"H{k}") if vq is None else (("왼쪽 벽 조각 " + str(vq[1]) if vq[0] == "L" else "오른쪽 벽 조각 " + str(vq[1] - 100)) + ("" if k < 6000 else " (" + str(k % 10 + 1) + ")")), virtual=vq is not None, auto=AUTOF.get(k), src=hm.get("source_id"), problems=hm.get("problem_ids", []), rgb=rgb_k, o=o.round(3).tolist(), e1=e1.round(5).tolist(), e2=e2.round(5).tolist(), n=n.round(5).tolist(),
                      grid=dict(a0=float(a0), b0=float(b0), step=STEP, w=w, h=h), cands=ent, default=DEF.get(k), unit=UNIT.get(k), base=int(PAR.get(k, 0)), skirt=SKR.get(k, [0, 0]), keep=bool(k in KEEP)))
np.concatenate(VB).tofile(O_ + "cand_v.bin"); np.concatenate(FB).tofile(O_ + "cand_f.bin"); np.concatenate(HB).astype(np.float32).tofile(O_ + "cand_h.bin"); np.concatenate(CB).tofile(O_ + "cand_c.bin")           # cand_c: 꼭짓점별 색 (0 0 0 = 홀드 색 그대로)
(np.concatenate(SI) if SI else np.zeros(0)).astype(np.uint32).tofile(O_ + "skirt_i.bin"); (np.concatenate(SP) if SP else np.zeros((0, 3))).astype(np.float32).tofile(O_ + "skirt_p.bin")           # 둘레 벽 자락: 꼭짓점 번호와 펴기 전 자리 (우리 모양을 쓸 때는 펴지 않은 자리로 되돌림)
json.dump(dict(holds=holds, migrate=MIG, groups=[dict(ks=g["ks"], pieces=g["pieces"]) for g in PAIRS], weights=PJ.get("weights") or {}, alias=ALIAS, alias_ids={HM[u]["hold_id"]: HM[k]["hold_id"] for u, k in ALIAS.items()}), open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False)
# ---- 4번 칸의 벽 = 깨끗한 벽: 원래 벽 윤곽의 패인 곳을 메우고 WALL_EXT 만큼 넓힌 범위에 GRID 간격 격자
m0 = np.zeros((RH, RW), np.uint8); cv2.fillPoly(m0, list(np.floor((V[F][:, :, :2] - RLO) / RS).astype(np.int32)), 1)
m0 = cv2.morphologyEx(m0, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(50 / RS) + 1,) * 2)); m0 = cv2.dilate(m0, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * WALL_EXT / RS) + 1,) * 2)); mf = cv2.GaussianBlur(m0.astype(np.float32), (0, 0), 5.0)
gw_, gh_ = int(RW * RS / GRID), int(RH * RS / GRID); mg = cv2.resize(mf, (gw_, gh_), interpolation=cv2.INTER_LINEAR) > 0.5; cell = mg[:-1, :-1] & mg[1:, :-1] & mg[:-1, 1:] & mg[1:, 1:]; jy, jx = np.nonzero(cell); vid = -np.ones((gh_, gw_), int)
usev = np.zeros((gh_, gw_), bool); usev[jy, jx] = usev[jy + 1, jx] = usev[jy, jx + 1] = usev[jy + 1, jx + 1] = True; vy, vx = np.nonzero(usev); vid[vy, vx] = np.arange(len(vy)); wxy = np.stack([RLO[0] + (vx + 0.5) * GRID, RLO[1] + (vy + 0.5) * GRID], 1)
WV = np.column_stack([wxy, wall_eval(wxy)[0]]); WF = np.concatenate([np.stack([vid[jy, jx], vid[jy, jx + 1], vid[jy + 1, jx + 1]], 1), np.stack([vid[jy, jx], vid[jy + 1, jx + 1], vid[jy + 1, jx]], 1)])
pad = b"\0" * ((3 * len(WV)) % 2); open(O_ + "base.bin", "wb").write(WV.astype(np.float32).tobytes() + WF.astype(np.uint32).tobytes() + np.full((len(WV), 3), 200, np.uint8).tobytes() + pad + np.zeros(len(WV), np.uint16).tobytes()); json.dump(dict(n=len(WV), m=len(WF)), open(O_ + "base.json", "w"))
np.savez_compressed(O_ + "wall_clean.npz", V=WV.astype(np.float32), F=WF.astype(np.int32), planes=np.array([np.concatenate(pl) for pl in WPL])); print("  깨끗한 벽 메시: 꼭짓점", len(WV), "면", len(WF))
print("홀드", len(holds), "개, 후보:", {key: sum(1 for h in holds if key in h["cands"]) for key in "OLR"}, "| 기본:", {key: sum(1 for h in holds if h["default"] == key) for key in "OLR"}, "| 꼭짓점", nv, "면", nf, "높이 지도 칸", nh, "| 둘레 자락 꼭짓점", ns)
print("  고를 수 있는 것: 우리 홀드", sum(1 for h in holds if "O" in h["cands"]), "| 왼쪽 벽", sum(1 for h in holds if "L" in h["cands"]), "(그중 짝 없는 조각", sum(1 for v in VIRT.values() if v[0] == "L"), ") | 오른쪽 벽", sum(1 for h in holds if "R" in h["cands"]), "(그중 짝 없는 조각", sum(1 for v in VIRT.values() if v[0] == "R"), ")")
print("받은 조각 놓기 (홀드, 조각, 출처, 벽에 맞춘 기울임, 깊이 옮김):")
for g in GINFO: print("  ", *g)
# ---- 2·3번 칸에서 누르면 어느 자리에 들어가는지: 받은 조각의 꼭짓점마다 자리 번호와 그 홀드 색을 넣음 (쪼갠 덩어리는 부분마다 다른 자리). tripo_composite.py 가 만든 glbL/glbR.bin 을 고침
for si, (nm, base, key) in enumerate(SRC):
    fn = O_ + "glb" + key
    if not os.path.exists(fn + ".json"): continue
    j = json.load(open(fn + ".json")); ix = GI[si]
    if j["n"] != len(ix): print("  glb" + key + ".bin 꼭짓점 수가 달라 번호를 못 넣음"); continue
    buf = bytearray(open(fn + ".bin", "rb").read()); oc = j["n"] * 12 + j["m"] * 12; ol = oc + j["n"] * 3 + (j["n"] * 3) % 2; col = np.frombuffer(buf, np.uint8, j["n"] * 3, oc).reshape(-1, 3); lab = np.frombuffer(buf, np.uint16, j["n"], ol); lab[:] = VLAB[si]
    for sl in np.unique(VLAB[si]):
        if sl: col[VLAB[si] == sl] = hold_rgb(int(sl)) if int(sl) in HM else [172, 172, 172]
    open(fn + ".bin", "wb").write(bytes(buf))
