"""3D 화면 메시(예전 돌출 보기 메시)의 모양을 사람이 말한 대로 고친 기록을 다시 적용한다.
기록: out/mesh3d/bkred_1102/relief_edits_1102-01.json  [{type, ...}, ...]  (순서대로 적용, export_viewer3d.py 가 부름)

type "facet": 홀드의 한 삼각형 영역을 평평한 면으로 펴고, 지정한 변은 날카로운 직선 모서리로.
  hold_pt  그 홀드 위의 한 점 (홀드 번호가 바뀌어도 찾을 수 있게), hold_id 참고용
  m, n, a1, a2  홀드가 붙은 벽판 평면 (점, 법선, 판 위 두 축)
  tri      삼각형 세 꼭짓점 [u, v, h] (벽판 좌표: 판 위 위치 u·v, 판에서 높이 h, cm)
  crease   날카롭게 할 변 [[i, j], ...] (tri 의 꼭짓점 번호), snap_cm 그 변에서 이 거리 안의 꼭짓점을 변 위로 붙임
"""
import json, os, numpy as np
from matplotlib.path import Path as MPath
from scipy.spatial import cKDTree


def _sm(x, it=3):
    """줄을 따라 살짝 고르게 (양 끝은 그대로)"""
    x = np.array(x, float)
    for _ in range(it): x = np.concatenate([x[:1], 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:], x[-1:]])
    return x


def _earclip(V, lp):
    """고리(꼭짓점 번호 목록, 방향 유지)를 귀 자르기로 삼각형들로 막음"""
    Q = V[lp]; c0 = Q.mean(0); ax = np.linalg.svd(Q - c0)[2]; q2 = np.stack([(Q - c0) @ ax[0], (Q - c0) @ ax[1]], 1)
    area = 0.5 * np.sum(q2[:, 0] * np.roll(q2[:, 1], -1) - np.roll(q2[:, 0], -1) * q2[:, 1]); sg = 1.0 if area >= 0 else -1.0
    idx = list(range(len(lp))); caps = []; guard = 0
    while len(idx) > 3 and guard < 3000:
        guard += 1; done = False
        for kk in range(len(idx)):
            i0, i1, i2 = idx[kk - 1], idx[kk], idx[(kk + 1) % len(idx)]; a_, b_, c_ = q2[i0], q2[i1], q2[i2]
            if sg * ((b_[0] - a_[0]) * (c_[1] - a_[1]) - (c_[0] - a_[0]) * (b_[1] - a_[1])) <= 1e-9: continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2): continue
                p_ = q2[j]; d1 = sg * ((b_[0] - a_[0]) * (p_[1] - a_[1]) - (p_[0] - a_[0]) * (b_[1] - a_[1])); d2 = sg * ((c_[0] - b_[0]) * (p_[1] - b_[1]) - (p_[0] - b_[0]) * (c_[1] - b_[1]))
                d3 = sg * ((a_[0] - c_[0]) * (p_[1] - c_[1]) - (p_[0] - c_[0]) * (a_[1] - c_[1]))
                if d1 > 0 and d2 > 0 and d3 > 0: inside = True; break
            if inside: continue
            caps.append([lp[i0], lp[i1], lp[i2]]); idx.pop(kk); done = True; break
        if not done: break
    if len(idx) == 3: caps.append([lp[idx[0]], lp[idx[1]], lp[idx[2]]])
    else: caps += [[lp[idx[0]], lp[idx[kk]], lp[idx[kk + 1]]] for kk in range(1, len(idx) - 1)]
    return caps


def apply_edits(V, L, P, path, F=None, collect=None):
    """V 꼭짓점(cm), L 꼭짓점별 홀드 번호, P 돌출, F 면(매끈하게 펴기에 필요) → 고친 V, P (복사본), F
    collect(dict)를 주면 collect["floor"] 에 '턱 밑 틈의 바닥으로 밀려 들어간 홀드 번호 꼭짓점'을 모아 줌 (틈 바닥은 벽이므로 벽 번호로 바꿔야 함)"""
    if not os.path.exists(path): return V, P, F
    V = V.astype(float).copy(); P = P.astype(float).copy(); kd = cKDTree(V); L = L.copy()        # L 은 여기서만 쓰는 사본: 다시 만든 면이 가져다 쓴 꼭짓점의 번호를 바로 반영해, 뒤의 고침이 옛 번호를 보지 않게
    for op in json.load(open(path, encoding="utf-8")):
        if op.get("off"): continue
        if op["type"] == "facet":
            k = int(L[kd.query(op["hold_pt"])[1]])
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); T = np.array(op["tri"], float)
            vi = np.where(L == k)[0]; X = V[vi] - m; u, v, h = X @ a1, X @ a2, X @ n; uv = np.stack([u, v], 1)
            co = np.linalg.solve(np.column_stack([T[:, :2], np.ones(3)]), T[:, 2]); plane = lambda q: q @ co[:2] + co[2]
            ins = MPath(T[:, :2]).contains_points(uv); hn = h.copy(); un = uv.copy(); hn[ins] = plane(uv[ins])
            for i, j in op.get("crease", []):                     # 변 가까운 꼭짓점은 변 위로 → 직선 모서리
                a, b = T[i, :2], T[j, :2]; ab = b - a; t = np.clip(((uv - a) @ ab) / (ab @ ab), 0, 1); pr = a + t[:, None] * ab
                near = np.linalg.norm(uv - pr, axis=1) < op.get("snap_cm", 0.7); un[near] = pr[near]; hn[near] = plane(pr[near])
            V[vi] = m + un[:, :1] * a1 + un[:, 1:] * a2 + hn[:, None] * n; P[vi] += hn - h
            print(f"  모양 고치기 facet: {op.get('hold_id')} 꼭짓점 {int(ins.sum())}개를 평면으로 (평균 {np.abs(hn - h)[ins].mean():.1f}cm 이동), 모서리 {len(op.get('crease', []))}개")
        elif op["type"] == "facets":                              # 여러 면: verts [u, v, h], faces [꼭짓점 번호...], crease [[i, j]...]
            k = int(L[kd.query(op["hold_pt"])[1]])
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); T = np.array(op["verts"], float)
            vi = np.where(L == k)[0]; X = V[vi] - m; u, v, h = X @ a1, X @ a2, X @ n; uv = np.stack([u, v], 1); hn = h.copy(); un = uv.copy(); nfl = 0
            for f in op["faces"]:
                q = T[f]; co = np.linalg.lstsq(np.column_stack([q[:, :2], np.ones(len(q))]), q[:, 2], rcond=None)[0]
                ins = MPath(q[:, :2]).contains_points(uv); hn[ins] = uv[ins] @ co[:2] + co[2]; nfl += int(ins.sum())
            for i, j in op.get("crease", []):
                a, b = T[i, :2], T[j, :2]; ab = b - a; t = np.clip(((uv - a) @ ab) / (ab @ ab), 0, 1); pr = a + t[:, None] * ab
                near = np.linalg.norm(uv - pr, axis=1) < op.get("snap_cm", 0.7); un[near] = pr[near]; hn[near] = T[i, 2] + t[near] * (T[j, 2] - T[i, 2])
            V[vi] = m + un[:, :1] * a1 + un[:, 1:] * a2 + hn[:, None] * n; P[vi] += hn - h
            print(f"  모양 고치기 facets: {op.get('hold_id')} 면 {len(op['faces'])}개, 꼭짓점 {nfl}개를 평면으로 (평균 {np.abs(hn - h).mean():.1f}cm 이동), 모서리 {len(op.get('crease', []))}개")
        elif op["type"] == "smooth_to_facets":                    # 한 점 둘레만 면 구조(verts, faces 전체)에 맞춰 매끈하게: 가운데는 완전히, r1 에서 0
            k = int(L[kd.query(op["hold_pt"])[1]])
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); T = np.array(op["verts"], float)
            vi = np.where(L == k)[0]; X = V[vi] - m; u, v, h = X @ a1, X @ a2, X @ n; uv = np.stack([u, v], 1)
            d = np.linalg.norm(uv - np.array(op["center"]), axis=1); sel = d < op["r1"]; est = np.full(len(uv), np.nan)
            for f in op["faces"]:
                for j in range(1, len(f) - 1):
                    a, b, c = T[f[0]], T[f[j]], T[f[j + 1]]; v0, v1 = b[:2] - a[:2], c[:2] - a[:2]; den = v0[0] * v1[1] - v1[0] * v0[1]
                    if abs(den) < 1e-9: continue
                    dd = uv - a[:2]; s_ = (dd[:, 0] * v1[1] - v1[0] * dd[:, 1]) / den; t_ = (v0[0] * dd[:, 1] - dd[:, 0] * v0[1]) / den
                    ins = sel & (s_ >= -1e-6) & (t_ >= -1e-6) & (s_ + t_ <= 1 + 1e-6); est[ins] = a[2] + s_[ins] * (b[2] - a[2]) + t_[ins] * (c[2] - a[2])
            ok = sel & np.isfinite(est); w = np.clip((op["r1"] - d[ok]) / (op["r1"] - op["r0"]), 0, 1); w = w * w * (3 - 2 * w)
            dh = w * (est[ok] - h[ok]); V[vi[ok]] += dh[:, None] * n; P[vi[ok]] += dh
            print(f"  모양 고치기 smooth: {op.get('hold_id')} 꼭짓점 {int(ok.sum())}개 (가장 많이 {np.abs(dh).max():.1f}cm, 평균 {np.abs(dh).mean():.1f}cm 이동)")
        elif op["type"] == "dent":                                # 한 점을 가운데로 오목하게 더 팜: center [u, v], radius, depth, dir [u, v, h](파 들어가는 방향, 단위 벡터)
            k = int(L[kd.query(op["hold_pt"])[1]])
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); dr = np.array(op["dir"], float); dr /= np.linalg.norm(dr)
            vi = np.where(L == k)[0]; X = V[vi] - m; uv = np.stack([X @ a1, X @ a2], 1)
            d = np.linalg.norm(uv - np.array(op["center"]), axis=1); sel = d < op["radius"]; w = (1 - (d[sel] / op["radius"]) ** 2) ** 2
            mv = op["depth"] * w[:, None] * (dr[0] * a1 + dr[1] * a2 + dr[2] * n); V[vi[sel]] += mv; P[vi[sel]] += mv @ n
            print(f"  모양 고치기 dent: {op.get('hold_id')} 꼭짓점 {int(sel.sum())}개, 가운데 {op['depth']}cm 더 팜 (반경 {op['radius']}cm)")
        elif op["type"] == "undercut":                            # 턱(가장자리 edge 폴리라인) 아래를 홀드 안쪽으로 파 넣음 → 손이 턱 밑으로 들어가는 틈
            k = int(L[kd.query(op["hold_pt"])[1]])
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); E = np.array(op["edge"], float); cen = np.array(op["centroid"], float)
            hv = np.where(L == k)[0]; Xh = V[hv] - m; huv = np.stack([Xh @ a1, Xh @ a2], 1); hh = Xh @ n; kh = cKDTree(huv)
            lo, hi = E.min(0) - 6, E.max(0) + 6; Xa = V - m; uva = np.stack([Xa @ a1, Xa @ a2], 1)
            ci = np.where((uva[:, 0] >= lo[0]) & (uva[:, 0] <= hi[0]) & (uva[:, 1] >= lo[1]) & (uva[:, 1] <= hi[1]) & (np.abs(Xa @ n) < 30))[0]
            uv = uva[ci]; h = Xa[ci] @ n; dist = np.full(len(ci), np.inf); side = np.zeros(len(ci))
            for a, b in zip(E[:-1], E[1:]):                         # 턱 선까지 거리, 바깥(+)/안(−)
                ab = b - a; t = np.clip(((uv - a) @ ab) / (ab @ ab), 0, 1); pr = a + t[:, None] * ab; dd = np.linalg.norm(uv - pr, axis=1)
                cr = ab[0] * (uv[:, 1] - a[1]) - ab[1] * (uv[:, 0] - a[0]); cc = ab[0] * (cen[1] - a[1]) - ab[1] * (cen[0] - a[0])
                u_ = dd < dist; dist[u_] = dd[u_]; side[u_] = -np.sign(cr[u_]) * np.sign(cc)
            s = dist * side                                          # 바깥 +, 안쪽 −
            htop = np.array([hh[i].max() if len(i) else 0.0 for i in kh.query_ball_point(uv, 3.0)])   # 그 자리 턱 높이
            r_ = np.where(htop > 0.5, h / np.maximum(htop, 1e-6), 1.0); g = 1 - np.clip((r_ - op.get("lip_from", 0.5)) / (op.get("lip_to", 0.9) - op.get("lip_from", 0.5)), 0, 1); g = g * g * (3 - 2 * g)   # 턱 높이의 lip_from 아래는 전부, lip_to 위는 그대로
            fs = np.where(s <= 0.3, 1.0, np.clip(1 - (s - 0.3) / (op["band_out"] - 0.3), 0, 1)) * (s > -op["band_in"])
            dl = op["depth"] * np.clip((htop - 1.5) / 3.0, 0, 1)      # 턱이 낮은 곳(끝으로 갈수록)은 덜 팜
            amt = dl * g * fs; ein = cen - uv; ein /= np.linalg.norm(ein, axis=1)[:, None] + 1e-9; mv = amt[:, None] * (ein[:, :1] * a1 + ein[:, 1:] * a2)
            V[ci] += mv; nz = amt > 0.05
            if collect is not None: collect.setdefault("floor", []).extend(ci[(h < 0.35) & (amt > 0.5) & (L[ci] == k)].tolist())
            print(f"  모양 고치기 undercut: {op.get('hold_id')} 꼭짓점 {int(nz.sum())}개를 턱 밑 안쪽으로 (가장 많이 {amt.max():.1f}cm, 평균 {amt[nz].mean():.1f}cm)")
        elif op["type"] == "slot":                                # 턱 선(edge) 밑의 낮은 틈을 턱 선에서 depth cm 안쪽까지: 낮은 꼭짓점(턱 밑·경사 밑동)을 그 깊이로 밀어 넣음
            k = int(L[kd.query(op["hold_pt"])[1]])                # 이미 더 깊은 곳은 그대로 (여러 번 적용해도 같음). 턱 윗면·두께는 안 건드림
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); E = np.array(op["edge"], float); cen = np.array(op["centroid"], float)
            hv = np.where(L == k)[0]; Xh = V[hv] - m; kh = cKDTree(np.stack([Xh @ a1, Xh @ a2], 1)); hh = Xh @ n
            lo, hi = E.min(0) - 8, E.max(0) + 8; Xa = V - m; uva = np.stack([Xa @ a1, Xa @ a2], 1)
            bl = op.get("base_labels", [])                               # 이 홀드가 얹힌 바닥(볼륨)의 번호: 벽처럼 취급
            ci = np.where((uva[:, 0] >= lo[0]) & (uva[:, 0] <= hi[0]) & (uva[:, 1] >= lo[1]) & (uva[:, 1] <= hi[1]) & (np.abs(Xa @ n) < 30) & ((L == k) | (L == 0) | np.isin(L, bl)))[0]
            uv = uva[ci]; h = Xa[ci] @ n; dist = np.full(len(ci), np.inf); side = np.zeros(len(ci)); nin = np.zeros((len(ci), 2)); along = np.zeros(len(ci))
            seg = np.linalg.norm(np.diff(E, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
            for j, (a, b) in enumerate(zip(E[:-1], E[1:])):
                ab = b - a; t = np.clip(((uv - a) @ ab) / (ab @ ab), 0, 1); pr = a + t[:, None] * ab; dd = np.linalg.norm(uv - pr, axis=1)
                sn = np.array([-ab[1], ab[0]]) / seg[j]; sn = sn if sn @ (cen - (a + b) / 2) > 0 else -sn      # 이 변의 안쪽 방향
                sd = -np.sign((uv - a) @ sn); sd[sd == 0] = 1                                                    # 바깥 +, 안 −
                rad = (pr - uv) / np.maximum(dd, 1e-6)[:, None] * sd[:, None]; dv = np.where((dd > 0.2)[:, None], rad, sn[None])
                u_ = dd < dist; dist[u_] = dd[u_]; side[u_] = sd[u_]; nin[u_] = dv[u_]; along[u_] = cum[j] + t[u_] * seg[j]
            s = dist * side
            htop = np.array([hh[i].max() if len(i) else 0.0 for i in kh.query_ball_point(uv, op.get("htop_r", 3.0))])
            cut = np.minimum(op["cut_cm"], op["cut_rel"] * htop)                                                 # 이 높이 아래만 밀어 넣음 (턱 두께는 그대로)
            tap = np.clip((cum[-1] - along) / op.get("taper_end", 3.0), 0, 1) * np.clip(along / max(op.get("taper_start", 0.0), 1e-6), 0, 1)
            dep = np.interp(along / cum[-1], *np.array(op["depth_profile"], float).T) if op.get("depth_profile") else op["depth"]   # depth_profile: [[턱 선을 따라간 비율 0~1, 깊이 cm]...]
            T = np.minimum(dep, op.get("depth_rel", 1e9) * htop) * np.clip((htop - 1.2) / 2.0, 0, 1) * tap             # 턱이 낮은 곳은 덜 깊게 (depth_rel: 턱 높이의 몇 배까지)
            need = np.clip(s + T, 0, None) * (s < op["band_out"]) * (s > -T - 0.5)
            fl = h < 0.35; g = 1 - np.clip((h - cut) / 0.4, 0, 1); g = g * g * (3 - 2 * g)
            amt = np.where(fl, need * np.where(s > 0, np.clip(1 - s / op["band_out"], 0, 1), 1.0), need * g)
            if "wall_out" in op: amt = np.where((L[ci] != k) & ~fl & (s > op["wall_out"]), 0.0, amt)        # 턱 선 바깥의 벽 꼭짓점(옆 홀드와의 사이)은 끌어들이지 않음
            V[ci] += amt[:, None] * (nin[:, :1] * a1 + nin[:, 1:] * a2); nz = amt > 0.05
            if collect is not None:
                fi_ = ci[fl & (amt > 0.5) & (L[ci] == k)].tolist()
                if bl: collect.setdefault("relabel", []).append((fi_, int(bl[0])))      # 틈 바닥은 얹힌 볼륨의 번호로
                else: collect.setdefault("floor", []).extend(fi_)
            print(f"  모양 고치기 slot: {op.get('hold_id')} 꼭짓점 {int(nz.sum())}개를 턱 밑 안쪽으로 (가장 많이 {amt.max():.1f}cm, 평균 {amt[nz].mean() if nz.any() else 0:.1f}cm)")
        elif op["type"] == "remove_cap":                          # 본체에서 접혀 나온 조각(벽판 좌표로 u < split(v), v0<v<v1, h>hmin 인 꼭짓점에 닿는 면)을 떼어 내고, 뗀 자리 구멍을 막음
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); X = V - m; u, v, h = X @ a1, X @ a2, X @ n
            if "box" in op:                                             # 상자(u0, u1, v0, v1, h0, h1) 안의 꼭짓점 (label_only 면 이 홀드 번호만)
                bx = op["box"]; sf = (u > bx[0]) & (u < bx[1]) & (v > bx[2]) & (v < bx[3]) & (h > bx[4]) & (h < bx[5])
                if op.get("label_only"): sf &= (L == int(L[kd.query(op["hold_pt"])[1]]))
            else:
                sp = np.array(op["split"], float); sgn = float(op.get("sign", -1))                 # sign −1: 선보다 −u 쪽(왼쪽), +1: +u 쪽(오른쪽)이 조각
                sf = (sgn * u > sgn * np.interp(v, sp[:, 0], sp[:, 1])) & (v > op["v0"]) & (v < op["v1"]) & (h > op["hmin"]) & (np.abs(u - sp[:, 1].mean()) < 12)
                if op.get("label_only"): sf &= (L == int(L[kd.query(op["hold_pt"])[1]]))
            if F is None: print("  !! 모양 고치기 remove_cap: 면 정보 없음"); continue
            tf = sf[F].any(1); Ff = F[tf]; dir_e = set()
            for a, b, c in Ff.tolist(): dir_e |= {(a, b), (b, c), (c, a)}
            bnd = [e for e in dir_e if (e[1], e[0]) not in dir_e]; nxt = {}
            for a, b in bnd: nxt.setdefault(a, []).append(b)
            loops, used = [], set()
            for a, b in bnd:
                if (a, b) in used: continue
                lp = [a]; cur = b; used.add((a, b))
                while cur != a and len(lp) < 400:
                    lp.append(cur); nb = [x for x in nxt.get(cur, []) if (cur, x) not in used]
                    if not nb: break
                    used.add((cur, nb[0])); cur = nb[0]
                if len(lp) >= 3: loops.append(lp)
            caps = []
            for lp in loops:                                           # 고리마다 귀 자르기(ear clipping)로 막음. 삼각형 방향은 뗀 면과 같게
                Q = V[lp]; c0 = Q.mean(0); ax = np.linalg.svd(Q - c0)[2]; q2 = np.stack([(Q - c0) @ ax[0], (Q - c0) @ ax[1]], 1)
                area = 0.5 * np.sum(q2[:, 0] * np.roll(q2[:, 1], -1) - np.roll(q2[:, 0], -1) * q2[:, 1]); sg = 1.0 if area >= 0 else -1.0
                idx = list(range(len(lp))); guard = 0
                while len(idx) > 3 and guard < 2000:
                    guard += 1; done = False
                    for k in range(len(idx)):
                        i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]; a_, b_, c_ = q2[i0], q2[i1], q2[i2]
                        cr = (b_[0] - a_[0]) * (c_[1] - a_[1]) - (c_[0] - a_[0]) * (b_[1] - a_[1])
                        if sg * cr <= 1e-9: continue
                        inside = False
                        for j in idx:
                            if j in (i0, i1, i2): continue
                            p_ = q2[j]; d1 = sg * ((b_[0] - a_[0]) * (p_[1] - a_[1]) - (p_[0] - a_[0]) * (b_[1] - a_[1])); d2 = sg * ((c_[0] - b_[0]) * (p_[1] - b_[1]) - (p_[0] - b_[0]) * (c_[1] - b_[1]))
                            d3 = sg * ((a_[0] - c_[0]) * (p_[1] - c_[1]) - (p_[0] - c_[0]) * (a_[1] - c_[1]))
                            if d1 > 0 and d2 > 0 and d3 > 0: inside = True; break
                        if inside: continue
                        caps.append([lp[i0], lp[i1], lp[i2]]); idx.pop(k); done = True; break
                    if not done: break
                if len(idx) == 3: caps.append([lp[idx[0]], lp[idx[1]], lp[idx[2]]])
                else: caps += [[lp[idx[0]], lp[idx[k]], lp[idx[k + 1]]] for k in range(1, len(idx) - 1)]      # 못 자른 나머지는 부채꼴로
            F = np.concatenate([F[~tf], np.array(caps, dtype=F.dtype).reshape(-1, 3)])
            print(f"  모양 고치기 remove_cap: {op.get('hold_id')} 조각 꼭짓점 {int(sf.sum())}개, 면 {int(tf.sum())}개를 떼고 구멍 {len(loops)}곳을 면 {len(caps)}개로 막음")
        elif op["type"] == "smooth_region":                       # 상자(벽판 좌표 box = [u0, u1, v0, v1, h0, h1]) 안의 접히고 갈라진 면을 매끈하게 폄 (상자 가장자리는 고정)
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); b = op["box"]; X = V - m; u, v, h = X @ a1, X @ a2, X @ n
            inb = (u > b[0]) & (u < b[1]) & (v > b[2]) & (v < b[3]) & (h > b[4]) & (h < b[5]); ri = np.where(inb)[0]
            if F is None or not len(ri): print("  !! 모양 고치기 smooth_region: 면 정보가 없거나 상자가 비었음"); continue
            uz = np.zeros(len(V), bool); uz[F.ravel()] = True; ri = ri[uz[ri]]                     # 면에서 빠진(떼어 낸) 꼭짓점은 건드리지 않음
            fs = F[np.isin(F, ri).any(1)]; e = np.concatenate([fs[:, [0, 1]], fs[:, [1, 2]], fs[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
            e = e[np.isin(e[:, 0], ri)]; e = np.unique(e, axis=0); loc = -np.ones(len(V), int); loc[ri] = np.arange(len(ri))
            deg = np.bincount(loc[e[:, 0]], minlength=len(ri)).astype(float); V0 = V[ri].copy()
            for _ in range(int(op.get("iters", 40))):
                acc = np.zeros((len(ri), 3)); np.add.at(acc, loc[e[:, 0]], V[e[:, 1]]); V[ri] += op.get("lam", 0.6) * (acc / np.maximum(deg, 1)[:, None] - V[ri])
            mv = np.linalg.norm(V[ri] - V0, axis=1); P[ri] += (V[ri] - V0) @ n
            print(f"  모양 고치기 smooth_region: {op.get('hold_id')} 꼭짓점 {len(ri)}개 매끈하게 (가장 많이 {mv.max():.1f}cm, 평균 {mv.mean():.1f}cm 이동)")
        elif op["type"] == "extend_lip":                          # 턱 끝을 바깥선(line = [[v, u_out]...])까지 늘임: 턱 끝은 전부, 뒤로 R cm 갈수록 덜
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); b = op["box"]; X = V - m; u, v, h = X @ a1, X @ a2, X @ n
            ln = np.array(op["line"], float); sg = float(op.get("sign", -1))                 # sign −1: 바깥이 −u 쪽
            inu = (u > b[0]) & (u < b[1]); kk_ = int(L[kd.query(op["hold_pt"])[1]])
            inb = (v > b[2]) & (v < b[3]) & (h > op["hmin"]) & (h < b[5]) & (u > b[0] - (op["R"] if sg > 0 else 0)) & (u < b[1] + (op["R"] if sg < 0 else 0)) & ((L == kk_) | inu)
            if F is not None: uz = np.zeros(len(V), bool); uz[F.ravel()] = True; inb &= uz      # 면에서 빠진(떼어 낸) 꼭짓점은 제외
            ri = np.where(inb)[0]; vb = np.round(v[ri]).astype(int); bins = np.arange(int(np.floor(b[2])), int(np.ceil(b[3])) + 1)
            nose = np.array([(sg * u[ri][(np.abs(v[ri] - c) < 1.0) & (h[ri] > op.get("nose_hmin", 2.0))]).max() if ((np.abs(v[ri] - c) < 1.0) & (h[ri] > op.get("nose_hmin", 2.0))).any() else np.nan for c in bins])
            ok = np.isfinite(nose); nose = np.interp(bins, bins[ok], nose[ok]); nose = np.convolve(np.pad(nose, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
            tgt = sg * np.interp(bins, ln[:, 0], ln[:, 1]); gap = np.clip(tgt - nose, 0, None)                # 얼마나 더 나가야 하는가 (이미 나가 있으면 0)
            tv = op.get("taper_v", 2.5); gap = gap * np.clip((bins - b[2]) / tv, 0, 1) * np.clip((b[3] - bins) / tv, 0, 1)   # 상자 위·아래 끝으로 갈수록 0
            g_ = np.interp(v[ri], bins, gap); nz_ = np.interp(v[ri], bins, nose); back = nz_ - sg * u[ri]       # 턱 끝에서 뒤로 얼마나
            w = np.clip(1 - back / op["R"], 0, 1); w = w * w * (3 - 2 * w); amt = g_ * w
            V[ri] += (sg * amt)[:, None] * a1; nzm = amt > 0.05
            print(f"  모양 고치기 extend_lip: {op.get('hold_id')} 꼭짓점 {int(nzm.sum())}개를 바깥선까지 (가장 많이 {amt.max():.1f}cm, 평균 {amt[nzm].mean() if nzm.any() else 0:.1f}cm)")
        elif op["type"] == "valley":                              # 두 홀드 사이 띠(벽판 좌표 u0<u<u1, v0<v<v1)를 벽 높이로: 어느 홀드 번호든 띠 안이면 낮추고 벽으로
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); Xa = V - m; u, v, h = Xa @ a1, Xa @ a2, Xa @ n
            ti, to = op.get("trans_in", 1.0), op.get("trans_out", 0.8)                # u1 쪽(이 홀드)·u0 쪽(옆 홀드)의 옆면 폭
            ci = np.where((u > op["u0"] - to) & (u < op["u1"] + ti) & (v > op["v0"]) & (v < op["v1"]) & (np.abs(h) < 30))[0]
            uu, vv, hh_ = u[ci], v[ci], h[ci]
            f = np.where(uu < op["u0"], np.clip((op["u0"] - uu) / to, 0, 1), np.where(uu > op["u1"], np.clip((uu - op["u1"]) / ti, 0, 1), 0.0)); f = f * f * (3 - 2 * f)
            tp = op.get("taper", 3.0); e = np.clip((vv - op["v0"]) / tp, 0, 1) * np.clip((op["v1"] - vv) / tp, 0, 1)
            hn = hh_ * (1 - e * (1 - f)); V[ci] += (hn - hh_)[:, None] * n; P[ci] += hn - hh_; nz = np.abs(hn - hh_) > 0.05
            if collect is not None: collect.setdefault("floor", []).extend(ci[(L[ci] > 0) & (f < 0.5) & (e > 0.5)].tolist())
            print(f"  모양 고치기 valley: {op.get('hold_id')} 꼭짓점 {int(nz.sum())}개를 벽 높이로 (가장 많이 {np.abs(hn - hh_).max():.1f}cm)")
        elif op["type"] == "lip_profile":                         # 턱 선(edge)을 따라 턱 밑을 다시 잡음: 윗면은 그대로, 윗면 아래에 있는 면(옆면·밑면·파인 곳)을
            k = int(L[kd.query(op["hold_pt"])[1]])                #   높이 cut 위는 턱 선 바로 안(옆면)으로 모아 메우고, cut 아래는 턱 선에서 depth_profile 깊이의 안쪽 벽으로 → 틈
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); E = np.array(op["edge"], float); cen = np.array(op["centroid"], float); bl = op.get("base_labels", [])
            uz = np.ones(len(V), bool)
            if F is not None: uz = np.zeros(len(V), bool); uz[F.ravel()] = True
            hv = np.where((L == k) & uz)[0]; Xh = V[hv] - m; kh = cKDTree(np.stack([Xh @ a1, Xh @ a2], 1)); hh = Xh @ n
            bi, bo = op.get("band_in", 9.0), op.get("band_out", 1.5); lo, hi = E.min(0) - bi - 2, E.max(0) + bi + 2; Xa = V - m; uva = np.stack([Xa @ a1, Xa @ a2], 1)
            ci = np.where((uva[:, 0] >= lo[0]) & (uva[:, 0] <= hi[0]) & (uva[:, 1] >= lo[1]) & (uva[:, 1] <= hi[1]) & (np.abs(Xa @ n) < 30) & uz & ((L == k) | (L == 0) | np.isin(L, bl)))[0]
            uv = uva[ci]; h = Xa[ci] @ n; dist = np.full(len(ci), np.inf); side = np.zeros(len(ci)); nin = np.zeros((len(ci), 2)); along = np.zeros(len(ci))
            seg = np.linalg.norm(np.diff(E, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
            for j, (a, b) in enumerate(zip(E[:-1], E[1:])):
                ab = b - a; t = np.clip(((uv - a) @ ab) / (ab @ ab), 0, 1); pr = a + t[:, None] * ab; dd = np.linalg.norm(uv - pr, axis=1)
                sn = np.array([-ab[1], ab[0]]) / seg[j]; sn = sn if sn @ (cen - (a + b) / 2) > 0 else -sn
                sd = -np.sign((uv - a) @ sn); sd[sd == 0] = 1
                rad = (pr - uv) / np.maximum(dd, 1e-6)[:, None] * sd[:, None]; dv = np.where((dd > 0.2)[:, None], rad, sn[None])
                u_ = dd < dist; dist[u_] = dd[u_]; side[u_] = sd[u_]; nin[u_] = dv[u_]; along[u_] = cum[j] + t[u_] * seg[j]
            s = dist * side                                                                                     # 바깥 +, 안쪽 −
            env = np.array([hh[i].max() if len(i) else 0.0 for i in kh.query_ball_point(uv, op.get("env_r", 1.3))])   # 그 자리의 윗면 높이
            htop = np.array([hh[i].max() if len(i) else 0.0 for i in kh.query_ball_point(uv, op.get("htop_r", 6.0))])
            T = np.interp(along / cum[-1], *np.array(op["depth_profile"], float).T); T = np.minimum(T, op.get("depth_rel", 1e9) * htop)
            cut = np.minimum(op["cut_cm"], op.get("cut_rel", 1.0) * htop); isk = L[ci] == k; fl = h < 0.35
            import trimesh as _tm                                                                              # 윗면이 아닌 면 = 법선이 위(벽 밖)를 안 보는 면 (옆면·밑면·파인 곳의 벽)
            vn = np.asarray(_tm.Trimesh(V, F, process=False).vertex_normals)[ci] @ n; vn = vn if np.median(vn[isk & (h > 0.5 * htop)]) > 0 else -vn
            under = isk & ~fl & (vn < op.get("under_dot", 0.35)) & (s > -bi) & (s < bo)
            w = np.clip((h - cut + 0.3) / 0.6, 0, 1); w = w * w * (3 - 2 * w); tgt = -(1 - w) * T - w * op.get("face_in", 0.2)    # cut 위: 옆면, 아래: 안쪽 벽
            amt = np.where(under, s - tgt, 0.0)                                                                   # + 안쪽으로, − 바깥으로
            need = np.where(s > 0, np.clip(s + T, 0, None) * np.clip(1 - s / bo, 0, 1), s + T) * (s < bo) * (s > -bi)   # 바닥 선: 안쪽 벽 자리로 (더 깊이 들어가 있던 곳은 바깥으로 메움)
            amt = np.where(fl & (isk | (s <= op.get("wall_out", 0.5))), need, amt)
            amt = np.where((along > 0.4) & (along < cum[-1] - 0.4), amt, 0.0)                                    # 턱 선의 양 끝 너머는 건드리지 않음
            V[ci] += amt[:, None] * (nin[:, :1] * a1 + nin[:, 1:] * a2); nz = np.abs(amt) > 0.05
            if collect is not None:
                fi_ = ci[fl & (amt > 0.5) & isk].tolist()
                if bl: collect.setdefault("relabel", []).append((fi_, int(bl[0])))
                else: collect.setdefault("floor", []).extend(fi_)
            print(f"  모양 고치기 lip_profile: {op.get('hold_id')} 꼭짓점 {int(nz.sum())}개 (안쪽으로 최대 {amt.max():.1f}cm, 바깥으로 최대 {-amt.min():.1f}cm)")
        elif op["type"] == "rebuild_underside":                   # 턱 선(edge)을 따라 턱 밑(옆면·밑면·파인 곳)의 면을 전부 떼고, 깨끗한 격자 면으로 다시 만듦
            k = int(L[kd.query(op["hold_pt"])[1]])                #   옆면(턱 끝 → 높이 cut) → 틈 천장(안쪽으로 depth_profile 만큼) → 안쪽 벽 → 바닥(얹힌 면)에 이음
            if k == 0 or F is None: print("  !! 모양 고치기 rebuild_underside: 홀드를 못 찾거나 면 정보 없음", op.get("hold_id")); continue
            import trimesh as _tm
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); E = np.array(op["edge"], float); cen = np.array(op["centroid"], float); bl = op.get("base_labels", [])
            uz = np.zeros(len(V), bool); uz[F.ravel()] = True; bi, bo = op.get("band_in", 9.0), op.get("band_out", 1.5)
            hv = np.where((L == k) & uz)[0]; Xh = V[hv] - m; kh = cKDTree(np.stack([Xh @ a1, Xh @ a2], 1)); hh = Xh @ n
            lo, hi = E.min(0) - bi - 2, E.max(0) + bi + 2; Xa = V - m; uva = np.stack([Xa @ a1, Xa @ a2], 1)
            ci = np.where((uva[:, 0] >= lo[0]) & (uva[:, 0] <= hi[0]) & (uva[:, 1] >= lo[1]) & (uva[:, 1] <= hi[1]) & (np.abs(Xa @ n) < 30) & uz & ((L == k) | (L == 0) | np.isin(L, bl)))[0]
            uv = uva[ci]; h = Xa[ci] @ n; dist = np.full(len(ci), np.inf); side = np.zeros(len(ci)); along = np.zeros(len(ci))
            seg = np.linalg.norm(np.diff(E, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)]); snl = []
            for j, (a, b) in enumerate(zip(E[:-1], E[1:])):
                ab = b - a; t = np.clip(((uv - a) @ ab) / (ab @ ab), 0, 1); pr = a + t[:, None] * ab; dd = np.linalg.norm(uv - pr, axis=1)
                sn = np.array([-ab[1], ab[0]]) / seg[j]; sn = sn if sn @ (cen - (a + b) / 2) > 0 else -sn; snl.append(sn)
                sd = -np.sign((uv - a) @ sn); sd[sd == 0] = 1; u_ = dd < dist; dist[u_] = dd[u_]; side[u_] = sd[u_]; along[u_] = cum[j] + t[u_] * seg[j]
            s = dist * side; snl = np.array(snl)
            Tf = lambda al: np.interp(al / cum[-1], *np.array(op["depth_profile"], float).T)
            vn = np.asarray(_tm.Trimesh(V, F, process=False).vertex_normals)[ci] @ n; isk = L[ci] == k
            htop = np.array([hh[i].max() if len(i) else 0.0 for i in kh.query_ball_point(uv, 6.0)]); env = np.array([hh[i].max() if len(i) else 0.0 for i in kh.query_ball_point(uv, op.get("env_r", 1.3))])
            if np.median(vn[isk & (h > 0.5 * htop)]) < 0: vn = -vn
            inter = (along > op.get("end_margin", 1.0)) & (along < cum[-1] - op.get("end_margin", 1.0)); T = Tf(along)
            rv = inter & (s > -bi) & (s < bo) & ((isk & ((vn < op.get("under_dot", 0.35)) | (h < 0.35) | (h < env - 1.5))) | (~isk & (s < -T - 0.3) & (h < 1.0)))
            if op.get("side_at_edge"): rv |= inter & isk & (s > -0.1) & (s < op.get("trim_out", 5.0))         # 옆면을 턱 선에 딱 맞춤: 선 밖으로 나간 부분은 떼어 냄
            if op.get("lip_fill"):                                                                            # 턱 선 안쪽 띠(lip_w)에서 비탈져 내려간 윗면을 주변 높이의 lip_fill 배까지 채움
                W_ = op.get("lip_w", 2.5); envw = np.array([hh[i].max() if len(i) else 0.0 for i in kh.query_ball_point(uv, W_ + 1.0)])
                wq = np.clip(1 - np.abs(s) / W_, 0, 1); wq = wq * wq * (3 - 2 * wq); up_ = np.clip(op["lip_fill"] * envw - h, 0, None) * wq * (inter & isk & ~rv & (s <= 0) & (s > -W_))
                V[ci] += up_[:, None] * n; P[ci] += up_; h = h + up_; print(f"    윗면 채움: 꼭짓점 {int((up_ > 0.05).sum())}개, 가장 많이 {up_.max():.1f}cm")
            sel = np.zeros(len(V), bool); sel[ci[rv]] = True; tf = sel[F].any(1); Ff = F[tf]; dir_e = set()
            for a, b, c in Ff.tolist(): dir_e |= {(a, b), (b, c), (c, a)}
            bnd = [e for e in dir_e if (e[1], e[0]) not in dir_e]; nxt = {}
            for a, b in bnd: nxt.setdefault(a, []).append(b)
            loops, used = [], set()
            for a, b in bnd:
                if (a, b) in used: continue
                lp = [a]; cur = b; used.add((a, b))
                while cur != a and len(lp) < 3000:
                    lp.append(cur); nb = [x for x in nxt.get(cur, []) if (cur, x) not in used]
                    if not nb: break
                    used.add((cur, nb[0])); cur = nb[0]
                if len(lp) >= 3: loops.append(lp)
            loops.sort(key=len, reverse=True); main = loops[0]; newF = []
            for lp in loops[1:]:                                                                             # 작은 구멍은 그냥 막음 (홀드 꼭짓점이 있으면 그 번호의 면으로)
                for t_ in _earclip(V, lp):
                    kk_ = [i_ for i_ in range(3) if L[t_[i_]] == k]; newF.append(t_[kk_[0] + 1:] + t_[:kk_[0] + 1] if kk_ else t_)
            # 큰 고리를 턱 쪽(이 홀드 번호)과 바닥 쪽(얹힌 면 번호)으로 나눔: 가장 긴 바닥 구간을 찾고 나머지가 턱 쪽
            isb = np.array([L[v_] != k for v_ in main]); nL = len(main); best = (0, 0); i_ = 0
            while i_ < 2 * nL:
                if isb[i_ % nL] and not isb[(i_ - 1) % nL]:
                    j_ = i_
                    while isb[j_ % nL] and j_ - i_ < nL: j_ += 1
                    if j_ - i_ > best[0]: best = (j_ - i_, i_ % nL)
                    i_ = j_
                else: i_ += 1
            nb_, b0 = best; Bc = [main[(b0 + t_) % nL] for t_ in range(nb_)]; Kc = [main[(b0 + nb_ + t_) % nL] for t_ in range(nL - nb_)]      # 고리 방향 그대로: Kc 다음 Bc
            def lp_al(v_):                                                                                   # 고리 꼭짓점의 턱 선 위치·거리·높이
                q = uva[v_]; bd, ba, bs = 1e18, 0.0, 0.0
                for j, (a, b) in enumerate(zip(E[:-1], E[1:])):
                    ab = b - a; t = np.clip(((q - a) @ ab) / (ab @ ab), 0, 1); d_ = np.linalg.norm(q - (a + t * ab))
                    if d_ < bd: bd, ba, bs = d_, cum[j] + t * seg[j], -np.sign((q - a) @ snl[j]) * d_
                return ba, bs, float((V[v_] - m) @ n)
            Ka = np.array([lp_al(v_) for v_ in Kc]); o_ = np.argsort(Ka[:, 0]); a_lo, a_hi = Ka[:, 0].min() + 0.5, Ka[:, 0].max() - 0.5
            rising = Ka[-1, 0] > Ka[0, 0]                                                                     # 턱 쪽 고리가 턱 선을 따라 올라가는 방향인가
            Cn = max(6, int((a_hi - a_lo) / op.get("col_cm", 1.3)) + 1); Rn = 8 if op.get("side_at_edge") else 7; cols = np.linspace(a_lo, a_hi, Cn)
            if not rising: cols = cols[::-1]
            pool = np.where(~np.isin(np.arange(len(V)), np.concatenate([F[~tf].ravel(), np.array(main)])))[0]   # 안 쓰는 꼭짓점(떼어 낸 것 포함)을 새 면에 다시 씀
            pool = pool[np.argsort(np.linalg.norm(V[pool] - (m + cen[0] * a1 + cen[1] * a2), axis=1))]         # 이 홀드에서 떼어 낸 것부터 씀
            if len(pool) < Cn * Rn: Cn = max(4, len(pool) // Rn); cols = np.linspace(a_lo, a_hi, Cn) if rising else np.linspace(a_hi, a_lo, Cn)
            gid = pool[:Cn * Rn].reshape(Rn, Cn); hr = _sm(np.interp(cols, Ka[o_, 0], Ka[o_, 2]), op.get("smooth", 3)); sr = _sm(np.interp(cols, Ka[o_, 0], Ka[o_, 1]), op.get("smooth", 3))
            jx = np.clip(np.searchsorted(cum, cols, side="right") - 1, 0, len(seg) - 1); tt = (cols - cum[jx]) / seg[jx]; O = E[jx] + tt[:, None] * (E[jx + 1] - E[jx]); Nn = snl[jx]
            for q in range(1, len(E) - 1):                                                                    # 꺾이는 곳 근처는 안쪽 방향을 부드럽게
                w_ = np.clip(1 - np.abs(cols - cum[q]) / 2.0, 0, 1)[:, None]; Nn = Nn * (1 - w_) + w_ * (snl[q - 1] + snl[q]) / 2
            Nn /= np.linalg.norm(Nn, axis=1)[:, None]
            hk = kh.query_ball_point(O + Nn * 2.0, 6.0); ht = _sm(np.array([hh[i].max() if len(i) else 0.0 for i in hk]), op.get("smooth", 3))
            Ba = np.array([lp_al(v_) for v_ in Bc]); Bm = Ba[Ba[:, 1] > -1.0] if (Ba[:, 1] > -1.0).sum() >= 4 else Ba; ob = np.argsort(Bm[:, 0])      # 입구 바로 앞 바닥(얹힌 면)의 높이
            hb = np.clip(_sm(np.interp(cols, Bm[ob, 0], Bm[ob, 2]), 6), -0.5, None) if op.get("floor_follow", True) else np.zeros(Cn)
            cc = hb + np.minimum(op["cut_cm"], op.get("cut_rel", 1.0) * (ht - hb)); cc = np.maximum(np.minimum(cc, hr - 0.8), hb + 0.6)             # 틈 높이는 그 자리 바닥에서부터
            Tc = np.minimum(Tf(cols), op.get("depth_rel", 1e9) * np.clip(ht - hb, 0, None)); D0 = np.full(Cn, 0.15) if op.get("side_at_edge") else -np.minimum(sr, -0.15); t1 = np.minimum(1, Tc)
            def offs(D):                                                                                      # 턱 선에서 안쪽으로 D 만큼. 모서리에서 서로 겹치는 점은 양옆을 곧게 이어 폄
                Q = O + Nn * D[:, None]; bad = (np.linalg.norm(Q[:, None] - O[None], axis=2) < 0.97 * D[None] - 0.05).any(1); bad[[0, -1]] = False
                if bad.any():
                    ix = np.arange(Cn); Q[bad] = np.stack([np.interp(ix[bad], ix[~bad], Q[~bad, 0]), np.interp(ix[bad], ix[~bad], Q[~bad, 1])], 1); Q = np.stack([_sm(Q[:, 0], 2), _sm(Q[:, 1], 2)], 1)
                return Q
            rows = [(D0, hr - 0.34 * (hr - cc)), (D0, hr - 0.67 * (hr - cc)), (D0, cc), (D0 + 0.5 * Tc, cc - 0.08 * t1), (D0 + Tc, cc - 0.2 * t1),
                    (D0 + Tc, hb + 0.5 * (cc - hb)), (D0 + Tc - 0.1 * t1, hb + 0.06)]
            if op.get("side_at_edge"): rows = [(D0, hr)] + rows                                               # 윗면을 턱 선까지 그 높이로 이어 붙이고 거기서 옆면이 내려감
            for r_, (D_, hh_) in enumerate(rows):
                uvn = offs(D_); V[gid[r_]] = m + uvn[:, :1] * a1 + uvn[:, 1:] * a2 + np.asarray(hh_)[:, None] * n; P[gid[r_]] = hh_
            for r_ in range(Rn - 1):                                                                          # 격자 면
                for j_ in range(Cn - 1):
                    a, b, c, d = gid[r_, j_], gid[r_, j_ + 1], gid[r_ + 1, j_ + 1], gid[r_ + 1, j_]; newF += [[c, a, b], [c, d, a]]                       # 면 번호 = 세 번째 꼭짓점 → 윗줄(홀드 번호)
            def zipper(Lc, Gc, tL=None, tG=None):                                                             # 고리 줄(Lc)과 격자 가장자리(Gc)를 지퍼처럼 이음 (고리 변의 방향 유지)
                out, i, j = [], 0, 0; sg_ = 1.0 if tG is None or tG[-1] >= tG[0] else -1.0                    #   tL·tG(턱 선 위치)를 주면 그 순서대로 (두 줄이 멀리 떨어져 있어도 안 꼬임)
                while i < len(Lc) - 1 or j < len(Gc) - 1:
                    if tL is not None: adv_l = j >= len(Gc) - 1 or (i < len(Lc) - 1 and sg_ * tL[i + 1] <= sg_ * tG[j + 1])
                    else: adv_l = j >= len(Gc) - 1 or (i < len(Lc) - 1 and np.linalg.norm(V[Lc[i + 1]] - V[Gc[j]]) <= np.linalg.norm(V[Lc[i]] - V[Gc[j + 1]]))
                    if adv_l: out.append([Lc[i], Lc[i + 1], Gc[j]]); i += 1
                    else: out.append([Lc[i], Gc[j + 1], Gc[j]]); j += 1
                return out
            newF += zipper(Kc, list(gid[0])) + zipper(Bc, list(gid[-1][::-1]), Ba[:, 0], cols[::-1])
            newF += [[gid[r_, 0], gid[r_ + 1, 0], Kc[0]] for r_ in range(Rn - 1)] + [[gid[-1, 0], Bc[-1], Kc[0]]]            # 양 끝 막기
            newF += [[Bc[0], gid[-1, -1], Kc[-1]]] + [[gid[r_ + 1, -1], gid[r_, -1], Kc[-1]] for r_ in range(Rn - 2, -1, -1)]
            F = np.concatenate([F[~tf], np.array(newF, dtype=F.dtype).reshape(-1, 3)])
            if collect is not None:
                collect.setdefault("reuse", []).append((gid[:-1].ravel().tolist(), k))                        # 다른 곳에서 가져다 쓴 꼭짓점: 번호를 따로 기록 (다음에 뽑을 때 원래대로 되돌림)
                collect.setdefault("reuse", []).append((gid[-1].tolist(), int(bl[0]) if bl else 0))           # 맨 아랫줄(바닥)은 얹힌 면의 번호로 (없으면 벽)
            L[gid[:-1].ravel()] = k; L[gid[-1]] = int(bl[0]) if bl else 0
            print(f"  모양 고치기 rebuild_underside: {op.get('hold_id')} 면 {int(tf.sum())}개를 떼고 격자 {Rn}x{Cn} + 이음 면 {len(newF)}개로 다시 만듦 (고리 {len(main)}점: 턱 {len(Kc)} / 바닥 {len(Bc)}, 작은 구멍 {len(loops) - 1}곳)")
        elif op["type"] == "valley_line":                         # 두 홀드 사이의 선(line, 벽판 좌표)을 따라 폭 2*half 의 틈을 벽 높이로. 선 양옆 trans cm 는 가파른 옆면
            k = int(L[kd.query(op["hold_pt"])[1]])                # 이 홀드 번호가 선 너머(옆 홀드 쪽)까지 넘어가 있으면 beyond cm 까지 벽 번호로
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); E = np.array(op["line"], float); cen = np.array(op["centroid"], float)
            hf, tr, by = op["half"], op.get("trans", 0.9), op.get("beyond", 0.0)
            lo, hi = E.min(0) - by - 3, E.max(0) + by + 3; Xa = V - m; uva = np.stack([Xa @ a1, Xa @ a2], 1)
            ci = np.where((uva[:, 0] >= lo[0]) & (uva[:, 0] <= hi[0]) & (uva[:, 1] >= lo[1]) & (uva[:, 1] <= hi[1]) & (np.abs(Xa @ n) < 30))[0]
            uv = uva[ci]; h = Xa[ci] @ n; dist = np.full(len(ci), np.inf); out = np.zeros(len(ci), bool); along = np.zeros(len(ci)); inseg = np.zeros(len(ci), bool)
            seg = np.linalg.norm(np.diff(E, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
            for j, (a, b) in enumerate(zip(E[:-1], E[1:])):
                ab = b - a; t = ((uv - a) @ ab) / (ab @ ab); tc = np.clip(t, 0, 1); pr = a + tc[:, None] * ab; dd = np.linalg.norm(uv - pr, axis=1)
                sn = np.array([-ab[1], ab[0]]) / seg[j]; sn = sn if sn @ (cen - (a + b) / 2) > 0 else -sn             # 이 홀드 쪽
                u_ = dd < dist; dist[u_] = dd[u_]; out[u_] = ((uv - a) @ sn)[u_] < 0; along[u_] = cum[j] + tc[u_] * seg[j]; inseg[u_] = ((t > -0.02) & (t < 1.02))[u_]
            f = np.clip((dist - hf) / tr, 0, 1); f = f * f * (3 - 2 * f); tp = op.get("taper", 2.0)
            e = np.clip(along / tp, 0, 1) * np.clip((cum[-1] - along) / tp, 0, 1)
            hn = h * (1 - e * (1 - f)); V[ci] += (hn - h)[:, None] * n; P[ci] += hn - h; nz = np.abs(hn - h) > 0.05
            if collect is not None:
                rel = ((L[ci] > 0) & (f < 0.5) & (e > 0.5)) | ((L[ci] == k) & out & inseg & (dist < by) & (e > 0.2))
                collect.setdefault("floor", []).extend(ci[rel].tolist())
            print(f"  모양 고치기 valley_line: {op.get('hold_id')} 꼭짓점 {int(nz.sum())}개를 낮춤 (가장 많이 {np.abs(hn - h).max():.1f}cm)")
        elif op["type"] == "trim_edge":                           # 가장자리를 자름선(line) 안쪽으로 다듬음: 선 바깥으로 삐져나온 덩어리는 벽 높이로, 선 안쪽 trans cm 는 가파른 옆면
            k = int(L[kd.query(op["hold_pt"])[1]])
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); E = np.array(op["line"], float); cen = np.array(op["centroid"], float)
            lo, hi = E.min(0) - op["band"] - 2, E.max(0) + op["band"] + 2; Xa = V - m; uva = np.stack([Xa @ a1, Xa @ a2], 1)
            ci = np.where((uva[:, 0] >= lo[0]) & (uva[:, 0] <= hi[0]) & (uva[:, 1] >= lo[1]) & (uva[:, 1] <= hi[1]) & (np.abs(Xa @ n) < 30) & ((L == k) | (L == 0)))[0]
            uv = uva[ci]; h = Xa[ci] @ n; dist = np.full(len(ci), np.inf); side = np.zeros(len(ci)); along = np.zeros(len(ci))
            seg = np.linalg.norm(np.diff(E, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
            for j, (a, b) in enumerate(zip(E[:-1], E[1:])):
                ab = b - a; t = ((uv - a) @ ab) / (ab @ ab); tc = np.clip(t, 0, 1); pr = a + tc[:, None] * ab; dd = np.linalg.norm(uv - pr, axis=1)
                sn = np.array([-ab[1], ab[0]]) / seg[j]; sn = sn if sn @ (cen - (a + b) / 2) > 0 else -sn
                sd = -((uv - a) @ sn); u_ = (dd < dist) & (t > -0.02) & (t < 1.02)                                # 선분 옆에 있는 점만 (끝 너머는 안 건드림)
                dist[u_] = dd[u_]; side[u_] = sd[u_]; along[u_] = cum[j] + tc[u_] * seg[j]
            ok = np.isfinite(dist); s = np.where(ok, side, -1e9)                                                  # 바깥 +, 안쪽 −
            tr = op.get("trans", 1.0); f = np.where(s >= 0, 0.0, np.clip(-s / tr, 0, 1)); f = np.where(s >= 0, 0.0, f * f * (3 - 2 * f)); f = np.where(s > op["band"], 1.0, f)
            e = np.clip(along / op.get("taper", 3.0), 0, 1) * np.clip((cum[-1] - along) / op.get("taper", 3.0), 0, 1); e = np.where(ok, e, 0.0)
            hn = h * (1 - e * (1 - f)); V[ci] += (hn - h)[:, None] * n; P[ci] += hn - h; nz = np.abs(hn - h) > 0.05
            if collect is not None: collect.setdefault("floor", []).extend(ci[(L[ci] == k) & (s > -0.3 * tr) & (s <= op["band"]) & (e > 0.5)].tolist())
            print(f"  모양 고치기 trim_edge: {op.get('hold_id')} 꼭짓점 {int(nz.sum())}개를 낮춤 (가장 많이 {np.abs(hn - h).max():.1f}cm)")
        elif op["type"] == "pyramid":                             # 볼륨을 평면 여러 개(planes: h = a u + b v + c, 벽판 좌표)의 가장 낮은 면으로 맞춤 = 각뿔. skip_poly 안은 patch_surface 가 새로 만드니 안 건드림
            k = int(L[kd.query(op["hold_pt"])[1]])
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); PLn = np.array(op["planes"], float); X = V - m
            ci = np.where(np.linalg.norm(X, axis=1) < op.get("radius", 110.0))[0]; uv = np.stack([X[ci] @ a1, X[ci] @ a2], 1); h = X[ci] @ n
            hh = uv @ PLn[:, :2].T + PLn[:, 2]; t = hh.min(1); res = h - t; skip = MPath(np.array(op["skip_poly"])).contains_points(uv) if op.get("skip_poly") else np.zeros(len(ci), bool)
            if op.get("only_poly"): skip |= ~MPath(np.array(op["only_poly"])).contains_points(uv)                 # only_poly: 이 다각형 안만 (한 군데만 평면으로 내릴 때)
            own = (L[ci] == k) & ~skip & (np.abs(res) < op.get("snap_cm", 1.5))                                 # 볼륨 번호 꼭짓점: 평면 가까이 있으면 평면 위로
            claim = (L[ci] == 0) & ~skip & (t > op.get("claim_min", 0.4)) & (np.abs(res) < op.get("claim_cm", 1.0))   # 볼륨 자리인데 벽 번호로 남은 꼭짓점 → 볼륨
            mv = own | claim; un = uv.copy(); rs = op.get("ridge_snap", 0.5); nr = 0; srt = np.sort(hh, 1)
            for i in range(len(PLn)):                                                                         # 능선(두 면이 만나는 선) 가까운 꼭짓점은 능선 위로 → 날카로운 직선 모서리
                for j in range(i + 1, len(PLn)):
                    dl = PLn[i] - PLn[j]; g = np.linalg.norm(dl[:2]); sd = (uv @ dl[:2] + dl[2]) / g
                    onr = mv & (np.abs(sd) < rs) & (srt[:, 1] >= np.maximum(hh[:, i], hh[:, j]) - 1e-9) & (t > 0.3)
                    un[onr] = uv[onr] - sd[onr, None] * dl[:2] / g; nr += int(onr.sum())
            hn = h.copy(); hn[mv] = (un[mv] @ PLn[:, :2].T + PLn[:, 2]).min(1)
            V[ci[mv]] = m + un[mv, :1] * a1 + un[mv, 1:] * a2 + hn[mv, None] * n; P[ci[mv]] += hn[mv] - h[mv]
            lump = ~skip & (t > op.get("claim_min", 0.4)) & (((L[ci] == 0) & (res >= op.get("claim_cm", 1.0))) | ((L[ci] == k) & (res >= op.get("snap_cm", 1.5)))); nl = 0   # 볼륨 위로 솟았는데 벽·볼륨 번호인 덩어리
            if op.get("lump_labels") and lump.any() and F is not None:                                        # → 메시로 이어져 있는 홀드(lump_labels)의 번호로 (도넛·검정 홀드의 몸통이 벽·볼륨 번호로 남아 있었음)
                loc = -np.ones(len(V), int); loc[ci] = np.arange(len(ci)); Fl = loc[F[(loc[F] >= 0).all(1)]]; ea = np.concatenate([Fl[:, 0], Fl[:, 1], Fl[:, 2], Fl[:, 1], Fl[:, 2], Fl[:, 0]]); eb = np.concatenate([Fl[:, 1], Fl[:, 2], Fl[:, 0], Fl[:, 0], Fl[:, 1], Fl[:, 2]])
                gl = np.where(np.isin(L[ci], op["lump_labels"]), L[ci], 0)
                for _ in range(400):
                    w = (gl[ea] > 0) & (gl[eb] == 0) & lump[eb]
                    if not w.any(): break
                    gl[eb[w]] = gl[ea[w]]
                got = lump & (gl > 0); nl = int(got.sum())
                for lb in np.unique(gl[got]):
                    if collect is not None: collect.setdefault("reuse", []).append((ci[got & (gl == lb)].tolist(), int(lb))); collect.setdefault("claim_ids", []).extend(ci[got & (gl == lb)].tolist())
                L[ci[got]] = gl[got]
            if collect is not None: collect.setdefault("reuse", []).append((ci[claim].tolist(), k)); collect.setdefault("claim_ids", []).extend(ci[claim].tolist())
            L[ci[claim]] = k; far = (L[ci] == k) & ~skip & ~mv
            print(f"  모양 고치기 pyramid: {op.get('hold_id')} 꼭짓점 {int(mv.sum())}개를 평면으로 (평균 {np.abs(hn - h)[mv].mean():.2f}cm, 가장 많이 {np.abs(hn - h)[mv].max():.1f}cm), 벽 번호였던 것 {int(claim.sum())}개 포함, 능선 {nr}개, 홀드로 돌려준 덩어리 {nl}개, 평면에서 먼 볼륨 꼭짓점 {int(far.sum())}개는 그대로")
        elif op["type"] == "patch_surface" and F is not None:     # 다각형(poly) 안의 면을 전부 떼고 '평면들(planes) + 그 위 홀드(data 파일의 높이 격자)'로 새로 만듦 (메시가 뭉개진 곳, relief_patch_from_cloud.py 가 자료를 만듦)
            from scipy.spatial import Delaunay
            from scipy import ndimage as _nd
            from skimage.measure import find_contours as _find_contours
            k = int(L[kd.query(op["hold_pt"])[1]])
            if k == 0: print("  !! 모양 고치기: 홀드를 못 찾음", op.get("hold_id")); continue
            m, n, a1, a2 = (np.array(op[x], float) for x in ("m", "n", "a1", "a2")); PLn = np.array(op["planes"], float); poly = np.array(op["poly"], float)
            Z = np.load(os.path.join(os.path.dirname(os.path.abspath(path)), op["data"])); gs = float(Z["step"]); nb = int(Z["nb"]); NRM = np.sqrt(1 + (PLn[:, :2] ** 2).sum(1))
            X = V - m; ua = np.stack([X @ a1, X @ a2], 1); ha = X @ n; sel = MPath(poly).contains_points(ua) & (ha > op.get("hmin", -4.0)) & (ha < op.get("hmax", 40.0)) & (np.linalg.norm(X, axis=1) < 150)
            oth = sel & ~np.isin(L, [0, k] + list(op.get("drop_labels", [])))
            if oth.any(): print("  !! patch_surface: 영역 안에 다른 홀드 꼭짓점", {int(a): int(b) for a, b in zip(*np.unique(L[oth], return_counts=True))}, "→ 그 꼭짓점은 남김"); sel &= ~oth
            tf = sel[F].any(1); Ff = F[tf]; de = {}
            for a, b in np.concatenate([Ff[:, [0, 1]], Ff[:, [1, 2]], Ff[:, [2, 0]]]): de[(int(a), int(b))] = de.get((int(a), int(b)), 0) + 1
            nxt = {a: b for (a, b), c in de.items() if (b, a) not in de}                                      # 떼어 낸 면들의 바깥 변 (방향 유지)
            loops, seen = [], set()
            for s0 in nxt:
                if s0 in seen: continue
                lp, cur = [], s0
                while cur in nxt and cur not in seen: seen.add(cur); lp.append(cur); cur = nxt[cur]
                loops.append(lp)
            loops.sort(key=len, reverse=True); lp = np.array(loops[0]); LPu = ua[lp]
            if len(loops) > 1: print("  !! patch_surface: 경계 고리가 여러 개", [len(x) for x in loops], "→ 가장 큰 것만 씀")
            if (LPu[:, 0] * np.roll(LPu[:, 1], -1) - np.roll(LPu[:, 0], -1) * LPu[:, 1]).sum() < 0: print("  !! patch_surface: 경계 고리 방향이 반대")
            F = F[~tf]; usedv = np.zeros(len(V), bool); usedv[F.ravel()] = True; pool = np.where(~usedv)[0]; cenp = poly.mean(0)
            pool = pool[np.argsort(np.linalg.norm(ua[pool] - cenp, axis=1))]; lpath = MPath(LPu); E0, E1 = LPu, np.roll(LPu, -1, 0)
            hk = [int(Z[f"k{i}"]) for i in range(nb)]; ICS = [i for i in range(nb) if str(hk[i]) in op.get("incut", {})]; GEO = {}   # ICS: 위쪽이 면에서 떨어진 홀드 (턱 뒤로 손이 들어감)
            def bilin(A_, o_, q):                                                                             # 격자 A_ 를 점 q (u, v) 에서 읽음
                x = np.clip((q - o_) / gs - 0.5, 0, np.array(A_.shape) - 1.001); i0 = np.floor(x).astype(int); f = x - i0
                return (A_[i0[:, 0], i0[:, 1]] * (1 - f[:, 0]) * (1 - f[:, 1]) + A_[i0[:, 0] + 1, i0[:, 1]] * f[:, 0] * (1 - f[:, 1]) + A_[i0[:, 0], i0[:, 1] + 1] * (1 - f[:, 0]) * f[:, 1] + A_[i0[:, 0] + 1, i0[:, 1] + 1] * f[:, 0] * f[:, 1])
            def resamp(c, sp_):                                                                               # 꺾은선을 간격 sp_ 로 다시 (양 끝 유지)
                sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]); ts = np.linspace(0, sl[-1], max(int(round(sl[-1] / sp_)), 4) + 1)
                return np.stack([np.interp(ts, sl, c[:, 0]), np.interp(ts, sl, c[:, 1])], 1)
            def pdist(q, B_):                                                                                 # 닫힌 꺾은선 B_ 까지의 거리
                A0, A1 = B_, np.roll(B_, -1, 0); ab = A1 - A0; tt = np.clip(((q[:, None] - A0) * ab).sum(2) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1); return np.linalg.norm(q[:, None] - (A0 + tt[..., None] * ab), axis=2).min(1)
            def tri_poly(B_, I_):                                                                             # 다각형 B_ 안을 안쪽 점 I_ 와 함께 삼각형으로 (반시계). 번호는 [B_, I_] 순서
                if len(I_): mid_ = (B_ + np.roll(B_, -1, 0)) / 2; rad_ = np.linalg.norm(np.roll(B_, -1, 0) - B_, axis=1) / 2 * 1.05; I_ = I_[(np.linalg.norm(I_[:, None] - mid_, axis=2) > rad_).all(1)]
                al = np.concatenate([B_, I_]) if len(I_) else B_; tr = Delaunay(al).simplices; tr = tr[MPath(B_).contains_points(al[tr].mean(1))]
                x0, x1, x2 = al[tr[:, 0]], al[tr[:, 1]], al[tr[:, 2]]; ar = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x2[:, 0] - x0[:, 0]) * (x1[:, 1] - x0[:, 1])
                tr = tr[np.abs(ar) > 1e-10]; ar = ar[np.abs(ar) > 1e-10]; tr[ar < 0] = tr[ar < 0][:, [0, 2, 1]]; te_ = set(map(tuple, np.sort(np.concatenate([tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]]), 1).tolist()))
                return tr, I_, sum((min(j, (j + 1) % len(B_)), max(j, (j + 1) % len(B_))) not in te_ for j in range(len(B_)))
            def incut_geo(i, fn):                                                                             # 바닥 윤곽을 아래 줄(면에 붙은 쪽)과 위 줄(면에서 떨어진 끝)로 나누고, 뒷면이 면에 붙는 선을 구함
                sp_ = op["incut"][str(hk[i])]; occ = np.pad(Z[f"g{i}"] > 0, 2); din = _nd.distance_transform_edt(occ) - _nd.distance_transform_edt(~occ) + 0.5
                q = Z[f"o{i}"] + (max(_find_contours(din, 0.0), key=len) - 2 + 0.5) * gs; q = q[:-1] if np.allclose(q[0], q[-1]) else q
                if (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum() < 0: q = q[::-1]
                iL, iR = int(q[:, 0].argmin()), int(q[:, 0].argmax()); ch = lambda a_, b_: q[a_:b_ + 1] if a_ <= b_ else np.concatenate([q[a_:], q[:b_ + 1]])
                low, upp = resamp(ch(iL, iR), fn * 0.8), resamp(ch(iR, iL), fn * 0.8); o1, o2 = np.argsort(low[:, 0]), np.argsort(upp[:, 0])          # 반시계라 아래 줄은 왼쪽 끝 → 오른쪽 끝, 위 줄은 오른쪽 끝 → 왼쪽 끝
                vb = lambda u_: np.interp(u_, low[o1, 0], low[o1, 1]); vt = lambda u_: np.interp(u_, upp[o2, 0], upp[o2, 1]); fr_ = sp_.get("frac", 0.6)
                v1 = lambda u_: vt(u_) - fr_ * (vt(u_) - vb(u_)); us = np.linspace(low[0, 0], low[-1, 0], 400); ln = np.stack([us, v1(us)], 1); ln[0] = low[0]; ln[-1] = low[-1]; ln = resamp(ln, fn * 0.8)
                T_ = upp[1:-1]; Gd = _nd.maximum_filter(Z[f"g{i}"], 5); tipG = bilin(Gd, Z[f"o{i}"], T_ - np.array([0, 0.5])); e_ = np.clip(np.minimum(T_[:, 0] - low[0, 0], low[-1, 0] - T_[:, 0]) / sp_.get("edge", 2.5), 0, 1); e_ = e_ * e_ * (3 - 2 * e_)
                dT = e_ * np.maximum(tipG - sp_.get("tip", 2.5), 0.35 * tipG); o3 = np.argsort(T_[:, 0]); dTu = lambda u_: np.interp(u_, T_[o3, 0], dT[o3], left=0, right=0)
                back = lambda q_: dTu(q_[:, 0]) * np.clip((q_[:, 1] - v1(q_[:, 0])) / np.maximum(vt(q_[:, 0]) - v1(q_[:, 0]), 0.3), 0, 1) ** sp_.get("pow", 1.2)   # 뒷면 높이: 붙는 선에서 0, 끝에서 dT
                thf = e_ * (tipG - dT) * 0.5; thu = lambda u_: np.interp(u_, T_[o3, 0], thf[o3], left=0, right=0); rr = sp_.get("round", 1.2)   # 끝을 둥글게: 끝에서 rr cm 안쪽까지, 겉면·뒷면이 반 두께씩 말려 가운데서 만남
                def fil(q_):
                    A0, A1 = upp[:-1], upp[1:]; ab = A1 - A0; tt = np.clip(((q_[:, None] - A0) * ab).sum(2) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
                    x = np.clip(np.linalg.norm(q_[:, None] - (A0 + tt[..., None] * ab), axis=2).min(1) / rr, 0, 1); return thu(q_[:, 0]) * (1 - np.sqrt(1 - (1 - x) ** 2))
                GEO[i] = dict(low=low, ln=ln, T=T_, dT=dT + thf, back=lambda q_: back(q_) + fil(q_), fil=fil, v1=v1, Gd=Gd, att=np.concatenate([low, ln[-2:0:-1]])); return GEO[i]
            def sheets(fn):                                                                                   # incut 홀드의 겉면(바닥 전체 위)과 뒷면(떨어진 부분 밑)을 따로 만듦
                out = {}
                for i in ICS:
                    g = GEO[i]; o_ = Z[f"o{i}"]; G0 = Z[f"g{i}"]; low, ln, T_ = g["low"], g["ln"], g["T"]; pO = np.concatenate([low, T_]); pK = np.concatenate([ln, T_])
                    occ = np.pad(G0 > 0, 2); din = _nd.distance_transform_edt(occ) - _nd.distance_transform_edt(~occ) + 0.5
                    rb = o_ + (max(_find_contours(din, op.get("rim_in", 0.3) / gs), key=len) - 2 + 0.5) * gs; rb = resamp(rb, fn * 0.8)[:-1]; rb = rb[MPath(pO).contains_points(rb)]; rb = rb[pdist(rb, pO) > 0.15]
                    hx = hexg(fn); xo = hx[MPath(pO).contains_points(hx)]; xo = xo[(pdist(xo, pO) > 0.6 * fn) & (cKDTree(rb).query(xo)[0] > 0.6 * fn)]; XO = np.concatenate([rb, xo])
                    xk = hx[MPath(pK).contains_points(hx)]; XK = xk[pdist(xk, pK) > 0.6 * fn]
                    tO, XO, mO = tri_poly(pO, XO); tK, XK, mK = tri_poly(pK, XK); nrb = int((cKDTree(XO).query(rb)[0] < 1e-9).sum()) if len(rb) else 0
                    ov = lambda q_: q_[:, 1] > g["v1"](q_[:, 0]); dO = np.where(np.arange(len(XO)) < nrb, bilin(g["Gd"], o_, XO), bilin(G0, o_, XO)); dO = np.where(ov(XO), np.maximum(dO - g["fil"](XO), g["back"](XO) + np.where(g["fil"](XO) > 1e-6, 0.0, op["incut"][str(hk[i])].get("min_th", 0.8))), dO)
                    out[i] = dict(pts=np.concatenate([T_, XO, XK]), d=np.concatenate([g["dT"], dO, g["back"](XK)]), tO=tO, tK=tK[:, [0, 2, 1]], nT=len(T_), nO=len(XO), nK=len(XK), miss=mO + mK)
                return out
            def dseg(q):                                                                                      # 경계 고리까지의 거리
                ab = E1 - E0; tt = np.clip(((q[:, None] - E0) * ab).sum(2) / (ab * ab).sum(1), 0, 1); return np.linalg.norm(q[:, None] - (E0 + tt[..., None] * ab), axis=2).min(1)
            def foot(q, i, grow=0.0):                                                                         # 홀드 i 의 바닥 안인가 (grow cm 넓혀서)
                G = Z[f"g{i}"]; o = Z[f"o{i}"]; r = int(round(grow / gs)); ij = np.floor((q - o) / gs).astype(int); occ = G > 0
                if r: occ = _nd.binary_dilation(np.pad(occ, r), iterations=r); ij = ij + r
                ok = (ij >= 0).all(1) & (ij[:, 0] < occ.shape[0]) & (ij[:, 1] < occ.shape[1]); out = np.zeros(len(q), bool); out[ok] = occ[ij[ok, 0], ij[ok, 1]]; return out
            def anyfoot(q, grow):
                out = np.zeros(len(q), bool)
                for i in range(nb): out |= foot(q, i, grow)
                return out
            def hexg(st):
                lo, hi = LPu.min(0), LPu.max(0); ys = np.arange(lo[1], hi[1], st * 0.866); pts = []
                for r_, y in enumerate(ys): xs = np.arange(lo[0] + (st / 2 if r_ % 2 else 0), hi[0], st); pts.append(np.stack([xs, np.full(len(xs), y)], 1))
                return np.concatenate(pts)
            def inside(q, st): q = q[lpath.contains_points(q)]; return q[dseg(q) > 0.6 * st] if len(q) else q
            def build(st, fn):
                c = inside(hexg(st), st); c = c[~anyfoot(c, 0.75)]; f_ = inside(hexg(fn), fn); f_ = f_[anyfoot(f_, 0.75)]; cr = []
                lines = [(PLn[i] - PLn[j], i, j) for i in range(len(PLn)) for j in range(i + 1, len(PLn))] + [(PLn[i], i, -1) for i in range(len(PLn))]   # 능선·밑변(면과 벽이 만나는 선)
                lo, hi = LPu.min(0), LPu.max(0); dg = np.linalg.norm(hi - lo)
                for dl, i, j in lines:
                    g = np.linalg.norm(dl[:2]); p0 = -dl[2] * dl[:2] / g ** 2; tdir = np.array([-dl[1], dl[0]]) / g; q = p0 + np.arange(-dg * 3, dg * 3, st * 0.8)[:, None] * tdir
                    q = q[(q >= lo).all(1) & (q <= hi).all(1)]; hq = q @ PLn[:, :2].T + PLn[:, 2]; srt = np.sort(hq, 1)
                    ok = ((np.abs(hq[:, i] - srt[:, 0]) < 1e-6) & (srt[:, 0] > -1e-6)) if j >= 0 else (np.abs(srt[:, 0]) < 1e-6)   # 실제 모서리인 구간만
                    cr.append(q[ok])
                cr = np.concatenate(cr)
                if len(cr): cr = inside(cr, st)
                if len(cr): cr = cr[~anyfoot(cr, 0.75)]
                if len(cr): c = c[cKDTree(cr).query(c)[0] > 0.5 * st]                                           # 모서리 위의 점 → 모서리가 곧게. 그 옆의 격자 점은 뺌
                rg, rt, rh = [], [], []                                                                           # 홀드 바닥 윤곽선 위(높이 0)와 바로 안쪽(제 높이)에 점을 두 줄 → 옆면이 톱니 없이 섬
                for i in range(nb):
                    if i in ICS:
                        g_ = incut_geo(i, fn); rg += [g_["low"], g_["ln"][1:-1]]; rt += [np.full(len(g_["low"]), 5), np.full(len(g_["ln"]) - 2, 6)]; rh += [np.full(len(g_["low"]), i), np.full(len(g_["ln"]) - 2, i)]; continue
                    occ = np.pad(Z[f"g{i}"] > 0, 2); din = _nd.distance_transform_edt(occ) - _nd.distance_transform_edt(~occ) + 0.5
                    for lev, tag in ((0.0, 1), (op.get("rim_in", 0.3) / gs, 2)):
                        for cn in _find_contours(din, lev):
                            q = Z[f"o{i}"] + (cn - 2 + 0.5) * gs; sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
                            if sl[-1] < 2 * fn: continue
                            ts = np.linspace(0, sl[-1], max(int(sl[-1] / (fn * 0.8)), 6), endpoint=False); q = np.stack([np.interp(ts, sl, q[:, 0]), np.interp(ts, sl, q[:, 1])], 1)
                            rg.append(q); rt.append(np.full(len(q), tag)); rh.append(np.full(len(q), i))
                rg, rt, rh = np.concatenate(rg), np.concatenate(rt), np.concatenate(rh); ok = lpath.contains_points(rg); ok[ok] = dseg(rg[ok]) > 0.6 * fn; rg, rt, rh = rg[ok], rt[ok], rh[ok]
                f_ = f_[cKDTree(rg).query(f_)[0] > 0.6 * fn]; c = c[cKDTree(rg).query(c)[0] > 0.6 * fn]
                if len(cr): cr = cr[cKDTree(rg).query(cr)[0] > 0.6 * fn]
                for i in ICS:                                                                                     # incut 홀드가 면에 붙은 자리 안의 점은 뺌 (그 자리는 홀드 겉면이 덮음)
                    ap_ = MPath(GEO[i]["att"]); f_ = f_[~ap_.contains_points(f_)]; c = c[~ap_.contains_points(c)]
                    if len(cr): cr = cr[~ap_.contains_points(cr)]
                ins = np.concatenate([c, f_, cr, rg]); tg_ = np.concatenate([np.zeros(len(c) + len(f_) + len(cr), int), rt]); hi_ = np.concatenate([-np.ones(len(c) + len(f_) + len(cr), int), rh])
                mid = (E0 + E1) / 2; rad = np.linalg.norm(E1 - E0, axis=1) / 2 * 1.05; ok = (np.linalg.norm(ins[:, None] - mid, axis=2) > rad).all(1)   # 경계 변을 지름으로 하는 원 안의 점은 뺌 (경계 변이 삼각형 변으로 남게)
                return ins[ok], tg_[ok], hi_[ok]
            st, fn = op.get("step", 1.0), op.get("fine", 0.5); ins, rtag, rhid = build(st, fn); XS = sheets(fn)
            while len(ins) + sum(len(x["pts"]) for x in XS.values()) > len(pool): st *= 1.1; fn *= 1.1; ins, rtag, rhid = build(st, fn); XS = sheets(fn)
            allp = np.concatenate([LPu, ins]); tri = Delaunay(allp).simplices; cen_ = allp[tri].mean(1); tri = tri[lpath.contains_points(cen_)]
            for i in ICS: tri = tri[~MPath(GEO[i]["att"]).contains_points(allp[tri].mean(1))]
            a_, b_, c_ = allp[tri[:, 0]], allp[tri[:, 1]], allp[tri[:, 2]]; ar2 = (b_[:, 0] - a_[:, 0]) * (c_[:, 1] - a_[:, 1]) - (c_[:, 0] - a_[:, 0]) * (b_[:, 1] - a_[:, 1])
            tri = tri[np.abs(ar2) > 1e-9]; ar2 = ar2[np.abs(ar2) > 1e-9]; tri[ar2 < 0] = tri[ar2 < 0][:, [0, 2, 1]]                 # 전부 반시계 (벽 밖을 봄)
            te = set(map(tuple, np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]).tolist())); nl_ = len(lp); miss = [i for i in range(nl_) if (i, (i + 1) % nl_) not in te]
            if miss: print(f"  !! patch_surface: 경계 변 {len(miss)}개가 새 면에 안 들어감 (틈이 생길 수 있음)")
            hq = ins @ PLn[:, :2].T + PLn[:, 2]; t = hq.min(1); fc = np.where(t > 0, hq.argmin(1), -1); base = np.column_stack([ins, np.maximum(t, 0)]); lab = np.where(t > op.get("base_min", 0.15), k, 0)
            for i in range(nb):
                if i in ICS: continue
                G = Z[f"g{i}"]; o = Z[f"o{i}"]; fi_ = int(Z[f"f{i}"]); q = (ins - o) / gs - 0.5; i0 = np.floor(q).astype(int); fr_ = q - i0; G0 = G; G = _nd.maximum_filter(G, 5)   # G: 가장자리 값이 0 과 섞이지 않게 넓힌 것 (윤곽 안쪽 줄에 씀)
                ok = (fc == fi_) & (i0 >= 0).all(1) & (i0[:, 0] < G.shape[0] - 1) & (i0[:, 1] < G.shape[1] - 1); i0 = i0[ok]; fr_ = fr_[ok]
                bil = lambda A_: (A_[i0[:, 0], i0[:, 1]] * (1 - fr_[:, 0]) * (1 - fr_[:, 1]) + A_[i0[:, 0] + 1, i0[:, 1]] * fr_[:, 0] * (1 - fr_[:, 1])
                                  + A_[i0[:, 0], i0[:, 1] + 1] * (1 - fr_[:, 0]) * fr_[:, 1] + A_[i0[:, 0] + 1, i0[:, 1] + 1] * fr_[:, 0] * fr_[:, 1])
                w = np.where(ok)[0]; ring = rhid[w] == i; bv = np.where(ring & (rtag[w] == 2), bil(G), np.where(rtag[w] == 0, bil(G0), 0.0))
                nf = np.array([-PLn[fi_, 0], -PLn[fi_, 1], 1.0]) / NRM[fi_]; base[w] += bv[:, None] * nf; hold = (bv > op.get("hold_min", 0.3)) | (ring & (rtag[w] == 2)); lab[w[hold]] = int(Z[f"k{i}"])
            ids = pool[:len(ins)]; V[ids] = m + base[:, :1] * a1 + base[:, 1:2] * a2 + base[:, 2:] * n; P[ids] = base[:, 2]
            gid = np.concatenate([lp, ids]); tg = gid[tri]; pr_ = np.concatenate([L[lp], lab])
            pr_ = np.where(pr_ == k, 1, np.where(pr_ == 0, 0, np.where(np.isin(pr_, hk), 3, 2)))[tri]; rot = pr_.argmax(1)                                                       # 면 번호 = 세 번째 꼭짓점의 번호: 홀드 > 볼륨 > 벽
            tg = np.where((rot == 0)[:, None], tg[:, [1, 2, 0]], np.where((rot == 1)[:, None], tg[:, [2, 0, 1]], tg)); F = np.concatenate([F, tg.astype(F.dtype)])
            nx = len(ins)
            for i in ICS:                                                                                     # incut 홀드: 겉면 + 뒷면. 아래 줄·붙는 선의 꼭짓점은 위에서 만든 것을 같이 씀
                x = XS[i]; g = GEO[i]; fi_ = int(Z[f"f{i}"]); nf = np.array([-PLn[fi_, 0], -PLn[fi_, 1], 1.0]) / NRM[fi_]; ra = np.where((rtag == 5) & (rhid == i))[0]; rl = np.where((rtag == 6) & (rhid == i))[0]
                if len(ra) != len(g["low"]) or len(rl) != len(g["ln"]) - 2: print(f"  !! patch_surface: 홀드 {hk[i]} 의 윤곽 점이 빠져 뒷면을 못 만듦"); continue
                xi = pool[nx:nx + len(x["pts"])]; nx += len(x["pts"]); xb = np.column_stack([x["pts"], x["pts"] @ PLn[fi_, :2] + PLn[fi_, 2]]) + x["d"][:, None] * nf
                V[xi] = m + xb[:, :1] * a1 + xb[:, 1:2] * a2 + xb[:, 2:] * n; P[xi] = xb[:, 2]; iT, iO, iK = xi[:x["nT"]], xi[x["nT"]:x["nT"] + x["nO"]], xi[x["nT"] + x["nO"]:]
                mO = np.concatenate([ids[ra], iT, iO]); mK = np.concatenate([ids[ra[:1]], ids[rl], ids[ra[-1:]], iT, iK]); tx = np.concatenate([mO[x["tO"]], mK[x["tK"]]])
                hv_ = np.zeros(len(V), bool); hv_[xi] = True; rot = hv_[tx].argmax(1); tx = np.where((rot == 0)[:, None], tx[:, [1, 2, 0]], np.where((rot == 1)[:, None], tx[:, [2, 0, 1]], tx))   # 세 번째 꼭짓점이 홀드 번호가 되게
                F = np.concatenate([F, tx.astype(F.dtype)]); ids = np.concatenate([ids, xi]); base = np.concatenate([base, xb]); lab = np.concatenate([lab, np.full(len(xi), hk[i])])
                if x["miss"]: print(f"  !! patch_surface: 홀드 {hk[i]} 겉면·뒷면의 윤곽 변 {x['miss']}개가 삼각형에 안 들어감")
                print(f"    홀드 {hk[i]}: 위쪽 {op['incut'][str(hk[i])].get('frac', 0.6):.0%} 가 면에서 떨어짐 — 겉면 {len(x['tO'])}면, 뒷면 {len(x['tK'])}면, 끝 높이 최고 {g['dT'].max():.1f}cm (끝 두께 {op['incut'][str(hk[i])].get('tip', 2.5)}cm)")
            if collect is not None:
                for lb in np.unique(lab): collect.setdefault("reuse", []).append((ids[lab == lb].tolist(), int(lb)))
                dq, jq = cKDTree(Z["cu"]).query(base); cc = Z["cc"][jq].astype(float); dflt = np.where((lab == 0)[:, None], op.get("wall_rgb", [118, 116, 110]), op.get("base_rgb", [42, 42, 46]))
                cc = np.where((dq < op.get("color_r", 8.0))[:, None], cc, dflt)                               # 홀드에 가려 점이 없는 곳도 가장 가까운 면의 색으로
                for i in range(nb):                                                                           # 홀드 꼭짓점의 색은 그 홀드의 점에서만 (볼륨 색이 섞이지 않게)
                    w = lab == hk[i]
                    if w.any(): cc[w] = Z[f"c{i}"][cKDTree(Z[f"p{i}"]).query(base[w])[1]]
                collect.setdefault("color", []).append((ids.tolist(), cc.astype(np.uint8)))
            L[ids] = lab
            print(f"  모양 고치기 patch_surface: {op.get('hold_id')} 면 {int(tf.sum())}개를 떼고 {len(tg)}개로 새로 만듦 (꼭짓점 {len(ins)}개, 간격 {st:.2f}/{fn:.2f}cm, 풀 {len(pool)}개), 홀드 " + ", ".join(f"{hk[i]}: {int((lab == hk[i]).sum())}개" for i in range(nb)))
    return V, P, F
