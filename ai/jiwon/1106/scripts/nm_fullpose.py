"""다음 자세 '전체' 후보 생성 + 검증 (정답 하나 맞히기가 아니라: 후보 k개 안에 실제 자세가 있나, 확률을 믿을 수 있나)

후보 하나 = 움직일 팔다리 조합 + 팔다리마다 접촉(H 홀드 / W 벽 / A 허공) + 위치
  조합: 트리(다중분류) / 접촉: 트리 / 위치: H = 홀드 순위 모델이 고른 실제 홀드, W·A = MDN 위치 후보
  후보 확률 = P(조합) × Π P(접촉) × P(위치)
맞음: 조합이 같고, 움직인 팔다리마다 접촉이 같고, 위치가 맞음
  위치 기준 ① 검토된 위치만: 사람이 찍은 도착점이 있을 때만 0.3 몸통 이내 (없으면 접촉만 봄)
          ② + YOLO 참고 위치: 사람 점이 없는 경우(허공 등)도 YOLO 손목/발목과 0.5 이내 (검토 안 된 값)
비교: 홀드 정보 있음 / 없음(H 위치도 MDN) / 기준선(빈도만)
사용: python scripts/nm_fullpose.py  → out/nextmove/fullpose.json
"""
import os, sys, json, time, itertools
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_experiments as E
import nm_experiments2 as X
import nm_holdrank as R

L, OUT = E.L, E.OUT
CTS = ['H', 'W', 'A']
KS = (1, 3, 5, 10)
VAR = 'YOLO + Mask R-CNN 홀드 + 다른 장면'
VARIANTS = {   # 이름: (H 위치에 홀드 순위, 접촉 종류마다 선택지 남김, 벽·허공 자리 보장, 접촉 모델, 조합에 주변 홀드, 순위에 문제 홀드 색)
    '홀드 정보 없음':          (False, False, False, 'plain', False, False),
    '홀드 정보 있음':          (True,  False, False, 'plain', False, False),
    '+ 벽·허공 자리 보장':     (True,  True,  True,  'plain', False, False),
    '+ 주변 홀드 정보':        (True,  True,  True,  'ctx',   True,  False),
    '+ 문제 홀드 색':          (True,  True,  True,  'plain', False, True),
    '+ 둘 다':                (True,  True,  True,  'ctx',   True,  True),
}
if os.environ.get('NM_VARS'):                           # 일부 방식만 돌리기 (쉼표 구분)
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in os.environ['NM_VARS'].split(',')}


def cand_idx(D, s, l, reach):
    """R.candidates 와 같은 조건, 박스 번호로"""
    if s['A'][l] is None or not len(D): return np.zeros(0, int)
    c = (D[:, 0:2] + D[:, 2:4]) / 2
    d = np.hypot(*(c - s['A'][l]).T) / s['T']
    held = ((s['A'][l] >= D[:, 0:2]) & (s['A'][l] <= D[:, 2:4])).all(1) | (d <= 0.15)
    return np.where((d <= reach[l]) & ~held)[0]


def ctx_feats(s, D, reach):
    """팔다리마다 주변 홀드 상황 10개: 닿는 범위·0.5·1.0 몸통 안 홀드 수, 가장 가까운 홀드 거리·방향, 지금 홀드 위인지,
    위/아래쪽 홀드 수, 위쪽 가장 가까운 홀드 거리"""
    out = []
    c = (D[:, 0:2] + D[:, 2:4]) / 2 if len(D) else np.zeros((0, 2))
    for l in L:
        a = s['A'][l]
        if a is None or not len(D): out += [np.nan] * 10; continue
        rel = (c - a) / s['T']; d = np.hypot(*rel.T)
        on = ((a >= D[:, 0:2]) & (a <= D[:, 2:4])).all(1).any() or (d.min() <= 0.15)
        far = d > 0.15; rr = rel[far]; dd = d[far]
        inr = dd <= reach[l]
        up = inr & (rr[:, 1] < -0.2); dn = inr & (rr[:, 1] > 0.2)
        k = np.argmin(dd) if len(dd) else None
        out += [inr.sum(), (dd <= 0.5).sum(), (dd <= 1.0).sum(),
                dd[k] if k is not None else np.nan, rr[k, 0] if k is not None else np.nan, rr[k, 1] if k is not None else np.nan,
                float(on), up.sum(), dn.sum(), dd[up].min() if up.any() else np.nan]
    return out


def touched_colors(s, D, LAB):
    """지금 장면에서 사람이 홀드(H)로 짚고 있는 점 아래 홀드의 색"""
    cols = []
    if not len(D): return cols
    c = (D[:, 0:2] + D[:, 2:4]) / 2
    for l in L:
        a = s['A'][l]
        if a is None or s['row'][f'a_{l}_ctH'] != 1: continue
        inside = ((a >= D[:, 0:2]) & (a <= D[:, 2:4])).all(1)
        d = np.hypot(*(c - a).T) / s['T']
        if inside.any():
            area = np.prod(D[:, 2:4] - D[:, 0:2], 1); k = np.where(inside)[0][np.argmin(area[inside])]
        elif d.min() <= 0.3: k = int(np.argmin(d))
        else: continue
        if np.isfinite(LAB[k]).all(): cols.append(LAB[k])
    return cols


def has(cd, t): return any(ct == t for ct, _ in cd[2].values())


def select(cands, k):
    """확률 순으로 고르되, k≥3이면 벽 또는 허공 자세 1자리, k≥5면 벽 1·허공 1자리를 보장"""
    if k < 3: return cands[:k]
    need = [lambda c: has(c, 'W'), lambda c: has(c, 'A')] if k >= 5 else [lambda c: has(c, 'W') or has(c, 'A')]
    picks = cands[:k - len(need)]
    for f in need:
        if any(f(c) for c in picks): extra = next((c for c in cands if not any(c is p for p in picks)), None)
        else: extra = next((c for c in cands if f(c)), None)
        if extra is not None: picks.append(extra)
    return sorted(picks, key=lambda z: -z[0])


def main():
    t0 = time.time()
    df = E.df
    # 평가용 정답 따로 보관 (사람 점 / YOLO 참고)
    HUM = np.stack([df[[f'y_{l}_dx', f'y_{l}_dy']].values for l in L], 1)
    REF = np.stack([df[[f'y_{l}_dx_ref', f'y_{l}_dy_ref']].values for l in L], 1)
    CT = df[[f'y_{l}_ct' for l in L]].values
    MOV = df[[f'y_{l}' for l in L]].values.astype(bool)
    # MDN 위치 학습은 YOLO 참고 위치까지 씀 (허공 위치도 배우도록)
    for l in L:
        df[f'y_{l}_dx'], df[f'y_{l}_dy'] = df[f'y_{l}_dx_ref'], df[f'y_{l}_dy_ref']
    E.D[:] = REF
    df.loc[:, :] = X.recenter(df.copy())
    F4 = E.cols_of(E.FSETS['④ +직전동작'])
    if os.environ.get('NM_ORIENT'):                     # + 손발 방향 (팀원 스켈레톤)
        F4 = F4 + [f'o_{l}_{a}' for l in L for a in 'xy']
    import nm_dataset as N                              # + A 장면 밖 맥락 (NM_CTX=mot,com,hist)
    for g in filter(None, os.environ.get('NM_CTX', '').split(',')):
        F4 = F4 + N.CTX_GROUPS[g]
    tag = os.environ.get('NM_TAG', '')

    # 홀드 후보 (팔다리마다) 특징 미리
    _, hm, S, mean, reach = R.load()
    S = [s for s in S if s['i'] in df.index]
    pos_of = {s['i']: k for k, s in enumerate(S)}
    import pickle
    hcol = pickle.load(open(os.path.join(OUT, 'holdcolor.pkl'), 'rb'))
    CTX = np.full((len(df), 40), np.nan)
    # 문제 홀드 색 = 이 영상에서 지금까지(이번 장면 포함) 사람이 홀드로 짚은 홀드들의 색 (앞으로 갈 곳은 안 봄)
    route = {}
    for s in sorted(S, key=lambda s: (s['video_id'], s['key'][1])):
        Dc, LAB = hcol.get(s['key'], (np.zeros((0, 7)), np.zeros((0, 3))))
        route[s['key']] = route.get(('last', s['video_id']), []) + touched_colors(s, Dc, LAB)
        route[('last', s['video_id'])] = route[s['key']]
    hrec, rstat = {}, []
    for si, s in enumerate(S):
        D = R.boxes(hm, s['key'], VAR)
        CTX[s['i']] = ctx_feats(s, D, reach)
        Dc, LAB = hcol.get(s['key'], (D, np.full((len(D), 3), np.nan)))
        rc = np.array(route[s['key']]) if route[s['key']] else None
        for l in L:
            ix = cand_idx(D, s, l, reach)
            if not len(ix): continue
            C = D[ix]
            y = R.hits(C, s['tgt'][l], s['T']) if l in s['tgt'] else np.zeros(len(C), bool)
            rd = np.min(np.linalg.norm(LAB[ix][:, None] - rc[None], axis=2), 1) if rc is not None and len(LAB) == len(D) else np.full(len(C), np.nan)
            F = R.feat(C, s, l, mean)
            hrec[(si, l)] = (C, F, y, np.c_[F, rd, rd <= 15, rd <= 25])
            if l in s['tgt'] and s['row'][f'y_{l}_ct'] == 'H': rstat += [(d_, y_) for d_, y_ in zip(rd, y)]
    rs = np.array(rstat, float)
    print('\n== 문제 홀드 색으로 후보 거르기 (실제 H 도착 팔다리의 후보들) ==')
    for th in (10, 15, 20, 25, 35):
        ok = np.isfinite(rs[:, 0]); keep = ok & (rs[:, 0] <= th)
        print(f'색 거리 ≤{th}: 정답 홀드 남는 비율 {keep[rs[:, 1] == 1].sum() / max((rs[:, 1] == 1).sum(), 1):.1%} | '
              f'후보 남는 비율 {keep.mean():.1%} | 색 모름 {1 - ok.mean():.1%}', flush=True)
    vids = np.array([s['video_id'] for s in S])
    folds = list(GroupKFold(5).split(S, groups=vids))
    print(f'동작 {len(S)}개 (홀드 지도 있는 것), 영상 {len(set(vids))}개 | 후보 홀드 준비 {time.time() - t0:.0f}s', flush=True)

    combo_all = df.moved.values
    res = {k: [] for k in list(VARIANTS) + ['prior']}
    calib = {k: [] for k in VARIANTS}
    for fi, (trS, teS) in enumerate(folds):
        te = np.array([S[k]['i'] for k in teS]); tvids = set(vids[teS])
        tr = np.array([i for i in df.index if df.video_id[i] not in tvids])
        Xtr, Xte = E.prep_X(df.iloc[tr], df.iloc[te], F4, fill=False)
        # 조합
        cnt = pd.Series(combo_all[tr]).value_counts(); keep = set(cnt[cnt >= 8].index)
        ytr = np.array([c if c in keep else '기타' for c in combo_all[tr]])
        XtrC, XteC = np.c_[Xtr, CTX[tr]], np.c_[Xte, CTX[te]]           # + 주변 홀드 상황
        cps = {}
        for use_ctx, (A_, B_) in ((False, (Xtr, Xte)), (True, (XtrC, XteC))):
            cm = HistGradientBoostingClassifier(**E.HGB).fit(A_, ytr); cps[use_ctx] = cm.predict_proba(B_); ccls = cm.classes_
        # 접촉 (움직인 팔다리): 기존 입력 / + 주변 홀드 상황
        ctps = {}
        for name, (A_, B_) in (('plain', (Xtr, Xte)), ('ctx', (XtrC, XteC))):
            ctp = np.zeros((len(te), 4, 3))
            for j in range(4):
                m = MOV[tr, j] & np.isin(CT[tr, j], CTS)
                mc = HistGradientBoostingClassifier(**E.HGB).fit(A_[m], CT[tr, j][m])
                pr = mc.predict_proba(B_)
                for k, c in enumerate(mc.classes_): ctp[:, j, CTS.index(c)] = pr[:, k]
            ctps[name] = ctp
        # 위치 MDN
        mdn = X.m_nn(tr, te, cols=F4, kind='mdn', K=3, seed=0)
        pi, mu = mdn['mix']
        # 홀드 순위
        trs = set(trS)
        sel_ = [(si, l) for (si, l), v in hrec.items() if si in trs and l in S[si]['tgt'] and v[2].any()]
        YY = np.concatenate([hrec[k][2] for k in sel_])
        hmods = {r: HistGradientBoostingClassifier(**R.HGB).fit(np.concatenate([hrec[k][3 if r else 1] for k in sel_]), YY) for r in (False, True)}
        # 기준선: 빈도
        pc_prior = cnt / cnt.sum()
        ct_prior = np.array([[np.mean(CT[tr, j][MOV[tr, j]] == c) for c in CTS] for j in range(4)])
        mean_ref = np.array([np.nanmean(REF[tr][MOV[tr, j], j], 0) for j in range(4)])

        for q, i in enumerate(te):
            si = pos_of[i]; s = S[si]
            opts = {v: {} for v in VARIANTS}
            for j, l in enumerate(L):
                mix = sorted([(pi[q, j, k], mu[q, j, k]) for k in range(pi.shape[2])], key=lambda z: -z[0])
                holds = {False: [], True: []}
                if (si, l) in hrec:
                    C, F, _, Fr = hrec[(si, l)]
                    c = (C[:, 0:2] + C[:, 2:4]) / 2 / s['T'] - s['A'][l] / s['T']
                    for r in (False, True):
                        p = hmods[r].predict_proba(Fr if r else F)[:, 1]; p = p / max(p.sum(), 1e-9)
                        holds[r] = [(p[k], c[k]) for k in np.argsort(-p)[:3]]
                for v, (use_hold, keep_each, _, ctn, _, use_route) in VARIANTS.items():
                    hold = holds[use_route]
                    o = []
                    for ci, ct in enumerate(CTS):
                        pos = hold if (ct == 'H' and use_hold and hold) else mix[:3 if ct != 'A' else 2]
                        oc = sorted([(ctps[ctn][q, j, ci] * w, ct, xy) for w, xy in pos], key=lambda z: -z[0])
                        o += oc[:2] if keep_each else oc
                    # keep_each: 접촉 종류마다 2개씩 남김 (확률 순 6개만 남기면 W·A 선택지가 아예 잘려 나감)
                    opts[v][l] = o if keep_each else sorted(o, key=lambda z: -z[0])[:6]
            truth = dict(moved=[l for j, l in enumerate(L) if MOV[i, j]], ct={l: CT[i, j] for j, l in enumerate(L)},
                         hum=HUM[i], ref=REF[i])
            for v, (_, _, quota, ctn, use_ctx, _) in VARIANTS.items():
                top_combos = sorted([(cps[use_ctx][q, k], c) for k, c in enumerate(ccls) if c != '기타'], key=lambda z: -z[0])[:6]
                cands = []
                for pc, c in top_combos:
                    limbs = c.split('+')
                    for combo in itertools.product(*[opts[v][l] for l in limbs]):
                        pr = pc * np.prod([o[0] for o in combo])
                        cands.append((pr, c, {l: (o[1], o[2]) for l, o in zip(limbs, combo)}))
                cands = sorted(cands, key=lambda z: -z[0])
                lists = {k: select(cands, k) if quota else cands[:k] for k in KS}
                res[v].append((i, {k: [judge(cd, truth) for cd in lists[k]] for k in KS}, truth))
                if v in diag:
                    # 어디서 틀리나: 0 조합 틀림 / 1 조합 맞고 접촉 틀림 / 2 접촉까지 맞고 위치 틀림 / 3 다 맞음
                    tc = '+'.join(truth['moved'])
                    ctr = {}
                    for l in truth['moved']:
                        j = L.index(l); t = truth['ct'][l]
                        if t in CTS:
                            pr = ctps[ctn][q, j]; ctr[l] = (t, pr[CTS.index(t)], int((pr > pr[CTS.index(t)]).sum()) + 1)
                    diag[v].append(dict(cat=cat_of(truth), k={k: max([stage(cd, truth) for cd in lists[k]], default=0) for k in KS},
                                     pool=max([stage(cd, truth) for cd in cands], default=0),
                                     combo_rank=next((r + 1 for r, (_, c) in enumerate(top_combos) if sorted(c.split('+')) == sorted(truth['moved'])), 99),
                                     ct=ctr, combo_p=next((p for p, c in top_combos if sorted(c.split('+')) == sorted(truth['moved'])), 0.0), tc=tc))
                calib[v] += [(cd[0], judge(cd, truth)[0]) for cd in cands[:max(KS)]]
            # 기준선
            cands = []
            for c, pc in pc_prior.items():
                if c == '기타': continue
                limbs = c.split('+')
                for cts in itertools.product(CTS, repeat=len(limbs)):
                    pr = pc * np.prod([ct_prior[L.index(l), CTS.index(ct)] for l, ct in zip(limbs, cts)])
                    cands.append((pr, c, {l: (ct, mean_ref[L.index(l)]) for l, ct in zip(limbs, cts)}))
            cands = sorted(cands, key=lambda z: -z[0])[:max(KS)]
            hs = [judge(cd, truth) for cd in cands]
            res['prior'].append((i, {k: hs[:k] for k in KS}, truth))
        print(f'fold {fi + 1}/5 ({time.time() - t0:.0f}s)', flush=True)

    out = report(res, calib)
    out['diagnosis'] = diag_report()
    fn = f'fullpose{tag}.json'
    json.dump(out, open(os.path.join(OUT, fn), 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=float)
    print('saved', fn, f'({time.time() - t0:.0f}s)')


diag = {'+ 벽·허공 자리 보장': [], '+ 둘 다': []}   # 단계별 진단을 남길 방식


def cat_of(t):
    return '허공 포함' if any(t['ct'][l] == 'A' for l in t['moved']) else ('벽 포함' if any(t['ct'][l] == 'W' for l in t['moved']) else '홀드만')


def stage(cd, truth):
    _, c, limbs = cd
    if sorted(c.split('+')) != sorted(truth['moved']): return 0
    if any(ct != truth['ct'][l] for l, (ct, _) in limbs.items()): return 1
    return 3 if judge(cd, truth)[0] else 2


def diag_report():
    return {v: diag_one(v, ds) for v, ds in diag.items()}


def diag_one(name, diag):
    print('\n== 진단: 어디서 틀리나 (' + name + ') — 각 단계까지 맞은 후보가 있는 비율 ==')
    out = {}
    for c in ('홀드만', '벽 포함', '허공 포함'):
        ds_ = [d for d in diag if d['cat'] == c]
        if not ds_: continue
        row = {}
        for key in [5, 10, 'pool']:
            lv = np.array([d['pool'] if key == 'pool' else d['k'][key] for d in ds_])
            row[key] = [np.mean(lv >= s) for s in (1, 2, 3)]
        cr = np.array([d['combo_rank'] for d in ds_])
        out[c] = dict(n=len(ds_), stages=row, combo_in_top6=np.mean(cr <= 6), combo_top1=np.mean(cr == 1))
        print(f'[{c}] n={len(ds_)} | 맞는 조합이 후보 조합 6개 안: {np.mean(cr <= 6):.1%} (1순위 {np.mean(cr == 1):.1%})')
        for key, (a, b, d3) in row.items():
            nm = '후보 전체' if key == 'pool' else f'k={key}'
            print(f'   {nm:<7} 조합 맞음 {a:.1%} → 접촉까지 {b:.1%} → 위치까지 {d3:.1%}')
    # 접촉 예측: 실제 W·A인 팔다리에 모델이 준 확률과 순위
    for t in ('W', 'A', 'H'):
        xs = [v for d in diag for v in d['ct'].values() if v[0] == t]
        if xs:
            p = np.array([x[1] for x in xs]); r = np.array([x[2] for x in xs])
            out['ct_' + t] = dict(n=len(xs), p_mean=p.mean(), rank1=np.mean(r == 1))
            print(f'실제 {t} 인 팔다리 {len(xs)}개: 모델이 {t}에 준 확률 평균 {p.mean():.2f}, {t}를 1순위로 맞힘 {np.mean(r == 1):.1%}')
    return out


def judge(cd, truth):
    """(검토된 위치만 맞음, +YOLO 참고 위치까지 맞음)"""
    _, c, limbs = cd
    if sorted(c.split('+')) != sorted(truth['moved']): return (False, False)
    a = b = True
    for l, (ct, xy) in limbs.items():
        j = L.index(l)
        if ct != truth['ct'][l]: return (False, False)
        h, r = truth['hum'][j], truth['ref'][j]
        if np.isfinite(h).all():
            ok = np.hypot(*(xy - h)) <= 0.3; a &= ok; b &= ok
        elif np.isfinite(r).all():
            b &= np.hypot(*(xy - r)) <= 0.5
    return (a, b)


def report(res, calib):
    out = {}
    cat = lambda t: '허공 포함' if any(t['ct'][l] == 'A' for l in t['moved']) else ('벽 포함' if any(t['ct'][l] == 'W' for l in t['moved']) else '홀드만')
    for mode, mi in (('검토된 위치만', 0), ('+YOLO 참고 위치', 1)):
        print(f'\n== 포함률 (후보 k개 안에 실제 다음 자세): 위치 기준 {mode} ==')
        print(f"{'':<16}" + ''.join(f'{"k=" + str(k):>9}' for k in KS) + '   | 종류별 k=5: 홀드만 / 벽 포함 / 허공 포함')
        for v, name in [('prior', '기준선 (빈도)')] + [(v, v) for v in VARIANTS]:
            row = {k: np.mean([any(h[mi] for h in hs[k]) for _, hs, _ in res[v]]) for k in KS}
            by = {}
            for c in ('홀드만', '벽 포함', '허공 포함'):
                xs = [any(h[mi] for h in hs[5]) for _, hs, t in res[v] if cat(t) == c]
                by[c] = (np.mean(xs) if xs else np.nan, len(xs))
            out[f'{mode} {name}'] = dict(coverage=row, by_type_k5={c: v_[0] for c, v_ in by.items()}, n_by_type={c: v_[1] for c, v_ in by.items()})
            print(f'{name:<28}' + ''.join(f'{row[k]:>9.1%}' for k in KS) + '   | ' + ' / '.join(f'{by[c][0]:.1%} (n={by[c][1]})' for c in by))
    print('\n== 확률 신뢰도 (후보에 붙인 확률 vs 실제로 맞은 비율, 검토된 위치 기준) ==')
    for v in VARIANTS:
        a = np.array(calib[v]); p, h = a[:, 0], a[:, 1].astype(float)
        bins = np.quantile(p, np.linspace(0, 1, 11)); idx = np.clip(np.searchsorted(bins, p, side='right') - 1, 0, 9)
        rows = [(p[idx == b].mean(), h[idx == b].mean(), (idx == b).sum()) for b in range(10) if (idx == b).any()]
        ece = sum(n * abs(pp - hh) for pp, hh, n in rows) / len(p)
        out[f'calibration {v}'] = dict(ece=ece, bins=rows)
        print(f"{v}: 평균 오차(ECE) {ece:.3f} | " +
              ' '.join(f'{pp:.2f}→{hh:.2f}' for pp, hh, _ in rows))
    return out


if __name__ == '__main__':
    main()
