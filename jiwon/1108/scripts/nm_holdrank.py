"""다음 동작 추천 12번: 홀드 후보 순위 모델 + 홀드 검출 상한 비교. 입력: out/nextmove/holdmap.pkl (nm_holdmap.py)

① 검출 조합별 상한: 실제 도착점이 후보 홀드 위에 있는 비율, 후보 수, 단순 규칙(평균 이동 근처 3개) 적중
② 순위 모델: 닿는 범위 홀드마다 "여기로 갈까" 점수(트리) → 상위 3개. 팔다리는 정답을 준 상태 / 영상 단위 5-fold
③ 끝까지(팔다리도 모델이 고름): 트리 팔다리 확률 × 홀드 점수 → 상위 3개. 같은 동작들에서 기존 최고(트리+MDN)와 비교
'맞음' = 고른 홀드 박스(각 변 15% 여유) 안에 실제 도착점이 있거나 홀드 중심이 0.3 몸통 이내
사용: python scripts/nm_holdrank.py
"""
import os, sys, csv, json, pickle, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import nm_dataset as ND

OUT = os.path.join(ROOT, 'out', 'nextmove')
L = ['lh', 'rh', 'lf', 'rf']
TOL, MARGIN = 0.3, 0.15
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, random_state=0)

Y25 = lambda D: (D[:, 5] == 0) & (D[:, 4] >= 0.25)
VARIANTS = {   # 이름: (다른 장면도 합치나, 박스 고르는 조건) — 고른 뒤 합침
    'YOLO (기존, 0.25)':                (False, Y25),
    'YOLO 낮은 임계값 (0.10)':           (False, lambda D: D[:, 5] == 0),
    'YOLO + Mask R-CNN 홀드':            (False, lambda D: Y25(D) | (D[:, 5] == 1)),
    'YOLO + Mask R-CNN 홀드·볼륨':       (False, lambda D: Y25(D) | (D[:, 5] > 0)),
    'YOLO + 다른 장면':                  (True,  Y25),
    'YOLO + Mask R-CNN 홀드 + 다른 장면': (True,  lambda D: Y25(D) | (D[:, 5] == 1)),
    '전부 (낮은 임계값·볼륨·다른 장면)':   (True,  lambda D: np.ones(len(D), bool)),
}
MAXSIDE = 0.8   # 박스 안에 들어가면 맞음으로 쳐 주는 최대 박스 크기 (몸통 단위) — 큰 볼륨 박스가 아무 점이나 '맞히는' 것 방지
_MCACHE = {}


def boxes(hm, key, name):
    k = (key, name)
    if k not in _MCACHE:
        from nm_holdmap import merge
        multi, sel = VARIANTS[name]; e = hm[key]
        parts = [e['single_raw']] + (e['warped'] if multi else [])
        parts = [p[sel(p)] for p in parts if len(p)]
        _MCACHE[k] = merge(np.concatenate(parts)) if parts and sum(map(len, parts)) else np.zeros((0, 7))
    return _MCACHE[k]


def load():
    ds = pd.read_pickle(os.path.join(OUT, os.environ.get('NM_DS', 'dataset.pkl')))
    hm = pickle.load(open(os.path.join(OUT, 'holdmap.pkl'), 'rb'))
    src = sorted(f for f in os.listdir(OUT) if f.startswith('sheet_') and f.endswith('.csv'))[-1]
    rows = {(r['video_id'], int(float(r['from_frame']))): r for r in csv.DictReader(open(os.path.join(OUT, src), encoding='utf-8-sig')) if r['status'] == 'done'}
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    mean = {l: ds[[f'y_{l}_dx', f'y_{l}_dy']].mean().values for l in L}
    reach = {l: np.nanpercentile(np.hypot(ds[f'y_{l}_dx'], ds[f'y_{l}_dy']), 95) for l in L}
    S = []
    for i, s in ds.iterrows():
        key = (s.video_id, int(s.from_frame))
        if key not in hm or key not in rows: continue
        r, info = rows[key], idx[s.video_id]; W, H = float(info['width']), float(info['height'])
        ap, bp = ND.parse_pts(r['a_pt']), ND.parse_pts(r['b_pt'])
        A = {l: None if ap[k] is None else np.array([ap[k][0] * W, ap[k][1] * H]) for k, l in enumerate(L)}
        B = {l: None if bp[k] is None else np.array([bp[k][0] * W, bp[k][1] * H]) for k, l in enumerate(L)}
        moved = [l for l in L if s[f'y_{l}'] == 1]
        still = [B[l] - A[l] for l in L if l not in moved and A[l] is not None and B[l] is not None]
        cam = np.median(still, 0) if still else np.zeros(2)
        tgt = {l: B[l] - cam for l in moved if A[l] is not None and B[l] is not None}
        S.append(dict(i=i, key=key, video_id=s.video_id, T=s.torso_px, A=A, tgt=tgt, moved=moved, row=s))
    return ds, hm, S, mean, reach


def hits(D, t, T):
    """박스 D 각각이 도착점 t를 맞혔나"""
    if not len(D): return np.zeros(0, bool)
    wh = D[:, 2:4] - D[:, 0:2]; pad = wh * MARGIN
    inside = ((t >= D[:, 0:2] - pad) & (t <= D[:, 2:4] + pad)).all(1) & (wh.max(1) / T <= MAXSIDE)
    c = (D[:, 0:2] + D[:, 2:4]) / 2
    return inside | (np.hypot(*(c - t).T) / T <= TOL)


def candidates(D, s, l, reach, keep_held=False, use_reach=True):
    """팔다리 l이 닿는 범위의 홀드 (기본: 지금 잡고 있는 홀드 = A 점이 박스 안이거나 0.15 이내는 뺌)"""
    if s['A'][l] is None or not len(D): return D[:0]
    c = (D[:, 0:2] + D[:, 2:4]) / 2; T = s['T']
    d = np.hypot(*(c - s['A'][l]).T) / T
    held = ((s['A'][l] >= D[:, 0:2]) & (s['A'][l] <= D[:, 2:4])).all(1) | (d <= 0.15)
    m = (d <= reach[l]) if use_reach else np.ones(len(D), bool)
    return D[m & (~held | keep_held)]


def feat(C, s, l, mean):
    T = s['T']; A = s['A']; a = A[l]
    c = (C[:, 0:2] + C[:, 2:4]) / 2; rel = (c - a) / T
    g = a / T + mean[l]; rg = c / T - g
    wh = (C[:, 2:4] - C[:, 0:2]) / T
    pts = [A[k] for k in L if A[k] is not None]; cen = np.mean(pts, 0)
    others = [A[k] for k in L if k != l and A[k] is not None]
    dmin = np.min([np.hypot(*(c - o).T) for o in others], 0) / T if others else np.zeros(len(C))
    held_any = np.zeros(len(C))
    for o in others: held_any = np.maximum(held_any, ((o >= C[:, 0:2]) & (o <= C[:, 2:4])).all(1))
    dist = np.hypot(*rel.T); order = np.argsort(np.argsort(dist)) / max(len(C), 1)
    r = s['row']
    lim = np.tile([l == k for k in L], (len(C), 1)).astype(float)
    prev = np.tile([r[f'p1_{k}'] for k in L] + [r[f'p2_{k}'] for k in L] + [r['p1_none']], (len(C), 1)).astype(float)
    ct = np.tile([r[f'a_{l}_ct{x}'] for x in 'HWA'], (len(C), 1)).astype(float)
    return np.c_[rel, dist, np.arctan2(rel[:, 1], rel[:, 0]), rg, np.hypot(*rg.T), wh, np.log(wh[:, 0] * wh[:, 1] + 1e-4),
                 C[:, 4], C[:, 5] == 0, C[:, 5] == 1, C[:, 5] == 2, C[:, 6], (c - cen) / T, dmin, held_any, order,
                 np.full(len(C), len(C)), lim, prev, ct]


def main():
    t0 = time.time()
    ds, hm, S, mean, reach = load()
    print(f'동작 {len(S)}개, 영상 {len({s["video_id"] for s in S})}개 | 닿는 범위', {l: round(v, 2) for l, v in reach.items()})
    out = {}

    # ① 검출 조합별 상한·규칙
    print('\n== ① 홀드 검출 조합 (팔다리는 맞췄다고 치고 "어디로"만) ==')
    for name in VARIANTS:
        cov, ncand, rule, cov_c, n = [], [], [], [], 0
        for s in S:
            D = boxes(hm, s['key'], name)
            for l, t in s['tgt'].items():
                h = hits(D, t, s['T']); cov.append(h.any())
                C = candidates(D, s, l, reach); hc = hits(C, t, s['T']); cov_c.append(hc.any()); ncand.append(len(C))
                if len(C):
                    c = (C[:, 0:2] + C[:, 2:4]) / 2; g = s['A'][l] + mean[l] * s['T']
                    rule.append(hc[np.argsort(np.hypot(*(c - g).T))[:3]].any())
                else: rule.append(False)
        out[name] = dict(n=len(cov), coverage=np.mean(cov), coverage_reach=np.mean(cov_c), n_cand=float(np.median(ncand)), rule3=np.mean(rule))
        print(f'{name:<26} 도착점이 홀드 위 {np.mean(cov):.1%} | 닿는 범위 후보 안 {np.mean(cov_c):.1%} | 후보 수 {np.median(ncand):.0f} | 규칙 3개 {np.mean(rule):.1%}', flush=True)

    # ② 순위 모델 (팔다리 정답 줌)
    vids = np.array([s['video_id'] for s in S]); folds = list(GroupKFold(5).split(S, groups=vids))
    print('\n== ② 홀드 후보 순위 모델 (팔다리는 맞췄다고 치고) ==')
    rank_res = {}
    for name in VARIANTS:
        rec = []                                     # (sample idx, limb, C, X, y)
        for si, s in enumerate(S):
            D = boxes(hm, s['key'], name)
            for l in L:
                C = candidates(D, s, l, reach)
                if not len(C): rec.append((si, l, C, None, None)); continue
                y = hits(C, s['tgt'][l], s['T']) if l in s['tgt'] else np.zeros(len(C), bool)
                rec.append((si, l, C, feat(C, s, l, mean), y))
        top1, top3, rule3 = [], [], []
        score_of = {}
        for tr, te in folds:
            trs, tes = set(tr), set(te)
            Xtr = np.concatenate([x for si, l, C, x, y in rec if si in trs and x is not None and l in S[si]['tgt'] and y.any()])
            ytr = np.concatenate([y for si, l, C, x, y in rec if si in trs and x is not None and l in S[si]['tgt'] and y.any()])
            m = HistGradientBoostingClassifier(**HGB).fit(Xtr, ytr)
            for si, l, C, x, y in rec:
                if si not in tes or x is None: continue
                p = m.predict_proba(x)[:, 1]; score_of[(si, l)] = (C, p)
                if l in S[si]['tgt']:
                    o = np.argsort(-p); top1.append(y[o[0]]); top3.append(y[o[:3]].any())
                    c = (C[:, 0:2] + C[:, 2:4]) / 2; g = S[si]['A'][l] + mean[l] * S[si]['T']
                    rule3.append(y[np.argsort(np.hypot(*(c - g).T))[:3]].any())
            for si in tes:                            # 후보가 아예 없던 경우는 틀림
                for l in S[si]['tgt']:
                    if (si, l) not in score_of: top1.append(False); top3.append(False); rule3.append(False)
        rank_res[name] = score_of
        out['rank ' + name] = dict(n=len(top3), top1=np.mean(top1), top3=np.mean(top3), rule3=np.mean(rule3))
        print(f'{name:<26} 규칙 3개 {np.mean(rule3):.1%} → 순위 모델 1순위 {np.mean(top1):.1%} / 3개 {np.mean(top3):.1%}  (n={len(top3)}, {time.time() - t0:.0f}s)', flush=True)

    # ③ 끝까지: 팔다리 확률(트리, 영상 단위 OOF) × 홀드 점수 vs 트리+MDN (같은 동작)
    if os.environ.get('NM_SKIP3'): return
    print('\n== ③ 팔다리까지 모델이 고를 때, 같은 동작에서 비교 ==')
    import nm_experiments as E
    import nm_experiments2 as X
    E.df.loc[:, :] = X.recenter(E.df.copy())
    F4 = E.cols_of(E.FSETS['④ +직전동작'])
    prob = np.zeros((len(E.df), 4)); mdn_hit = {}
    from nm_combined import tree_prob
    for tr, te in E.folds:
        prob[te] = tree_prob(tr, te, F4)
        p = X.m_nn(tr, te, cols=F4, kind='mdn', K=3, seed=0, prob_fn=tree_prob)
        for k, i in enumerate(te):
            best = np.inf
            for (l, dx, dy) in p['cand'][k][:3]:
                j = L.index(l)
                if E.Y[i, j] and np.isfinite(E.D[i, j]).all(): best = min(best, np.hypot(dx - E.D[i, j, 0], dy - E.D[i, j, 1]))
            mdn_hit[i] = best <= TOL
    pos = {i: k for k, i in enumerate(E.df.index)}
    for name, score_of in rank_res.items():
        h3, m3, h3_pt = [], [], []
        for si, s in enumerate(S):
            if not s['tgt']: continue
            pl = prob[pos[s['i']]]
            cand = []
            for l in L:
                if (si, l) not in score_of: continue
                C, p = score_of[(si, l)]; q = p / max(p.sum(), 1e-9)
                for k in range(len(C)): cand.append((pl[L.index(l)] * q[k], l, C[k]))
            cand.sort(key=lambda z: -z[0])
            ok = [l in s['tgt'] and hits(c[None], s['tgt'][l], s['T'])[0] for _, l, c in cand[:3]]
            okp = [l in s['tgt'] and np.hypot(*(((c[0:2] + c[2:4]) / 2) - s['tgt'][l])) / s['T'] <= TOL for _, l, c in cand[:3]]
            h3.append(any(ok)); h3_pt.append(any(okp)); m3.append(mdn_hit[s['i']])
        out['e2e ' + name] = dict(n=len(h3), hold_top3=np.mean(h3), hold_top3_center=np.mean(h3_pt), mdn_top3=np.mean(m3))
        print(f'{name:<26} 트리+MDN(기존 최고) {np.mean(m3):.1%} → 트리+홀드 순위 {np.mean(h3):.1%} (홀드 중심 0.3 기준 {np.mean(h3_pt):.1%})  n={len(h3)}', flush=True)
    json.dump(out, open(os.path.join(OUT, 'holdrank.json'), 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=float)
    print('saved holdrank.json', f'({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
