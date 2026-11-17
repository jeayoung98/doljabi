"""다음 동작 추천 실험 0·1·2·9·10 (+피처 묶음 중요도). 입력: out/nextmove/dataset.pkl (nm_dataset.py)

공통: 영상 단위 5-fold, 학습 쪽만 좌우 반전 추가.
지표
  combo  : 움직인 팔다리 조합을 정확히 맞힘 (예: 왼손 / 왼발+오른발)
  top1   : 1순위 팔다리가 실제 움직인 팔다리 중 하나
  err    : 실제 움직인 팔다리의 도착 위치 오차 중앙값 (몸통 길이 단위)
  hit3@.3: 후보 3개(팔다리+위치) 중 하나가 실제 움직인 팔다리 & 0.3 이내   (@.5도 같이)
  ct     : 실제 움직인 팔다리의 도착 접촉(H/W/A) 정확도
사용: python scripts/nm_experiments.py
"""
import os, json, time, warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')   # 데이터가 작아서 스레드 여러 개면 오히려 8배 느림
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'out', 'nextmove')
L = ['lh', 'rh', 'lf', 'rf']
KO = {'lh': '왼손', 'rh': '오른손', 'lf': '왼발', 'rf': '오른발'}
SWAP = {'lh': 'rh', 'rh': 'lh', 'lf': 'rf', 'rf': 'lf'}

df = pd.read_pickle(os.path.join(OUT, os.environ.get('NM_DS', 'dataset.pkl'))).reset_index(drop=True)
JC = [c for c in df.columns if c.startswith('j_')]
G = {
    '끝점': [f'a_{l}_{s}' for l in L for s in ('x', 'y', 'miss')],
    '접촉': [f'a_{l}_ct{c}' for l in L for c in 'HWA'],
    '관절': JC,
    '직전동작': [f'p{h}_{l}' for h in (1, 2) for l in L] + ['p1_none', 'p2_none', 'k_in_attempt'],
    '체형·리치': ['b_arm', 'b_leg', 'b_shoulder'] + [f'r_{l}' for l in L],
}
FSETS = {
    '① 끝점': ['끝점'],
    '② +접촉': ['끝점', '접촉'],
    '③ +관절': ['끝점', '접촉', '관절'],
    '④ +직전동작': ['끝점', '접촉', '관절', '직전동작'],
    '⑤ +체형·리치': ['끝점', '접촉', '관절', '직전동작', '체형·리치'],
}
cols_of = lambda gs: [c for g in gs for c in G[g]]


def mirror(d):
    """좌우 반전: x 부호 뒤집고 왼↔오른 바꿈"""
    m = d.copy()
    ren = {}
    for c in d.columns:
        n = c
        for l in L:
            if f'_{l}_' in c or c.endswith(f'_{l}'): n = c.replace(l, SWAP[l]); break
        if c.startswith('j_l_'): n = 'j_r_' + c[4:]
        elif c.startswith('j_r_'): n = 'j_l_' + c[4:]
        ren[c] = n
    m = m.rename(columns=ren)
    for c in m.columns:
        if (c.startswith(('a_', 'j_', 'o_', 'c_')) and c.endswith('_x')) or c.endswith('_dx'):
            m[c] = -m[c]
    m['moved'] = d['moved'].map(lambda s: '+'.join(x for x in L if SWAP[x] in s.split('+')))
    return m[d.columns]


Y = df[[f'y_{l}' for l in L]].values.astype(bool)
D = np.stack([df[[f'y_{l}_dx', f'y_{l}_dy']].values for l in L], 1)   # n,4,2
CT = df[[f'y_{l}_ct' for l in L]].values
A_Y = df[[f'a_{l}_y' for l in L]].values


def score(pred, idx):
    """pred: dict(combo=[set], rank=[4 limb order], pt=n,4,2, cand=[[(l,dx,dy)]], ct=n,4)"""
    r = dict(combo=[], top1=[], err=[], h3=[], h5=[], ct=[])
    for k, i in enumerate(idx):
        true = {L[j] for j in range(4) if Y[i, j]}
        r['combo'].append(pred['combo'][k] == true)
        r['top1'].append(pred['rank'][k][0] in true)
        best = np.inf
        for (l, dx, dy) in pred['cand'][k][:3]:
            j = L.index(l)
            if Y[i, j] and np.isfinite(D[i, j]).all(): best = min(best, np.hypot(dx - D[i, j, 0], dy - D[i, j, 1]))
        if any(Y[i, j] and np.isfinite(D[i, j]).all() for j in range(4)):   # 사람이 찍은 도착점이 있는 동작만 채점
            r['h3'].append(best <= 0.3); r['h5'].append(best <= 0.5)
        for j in range(4):
            if Y[i, j] and np.isfinite(D[i, j]).all(): r['err'].append(np.linalg.norm(pred['pt'][k][j] - D[i, j]))
            if Y[i, j] and CT[i, j] in ('H', 'W', 'A'): r['ct'].append(pred['ct'][k][j] == CT[i, j])
    return r


def merge(rs):
    out = {k: [] for k in rs[0]}
    for r in rs:
        for k in r: out[k] += r[k]
    return dict(combo=np.mean(out['combo']), top1=np.mean(out['top1']), err=np.median(out['err']),
                hit3_03=np.mean(out['h3']), hit3_05=np.mean(out['h5']), ct=np.mean(out['ct']), n=len(out['combo']))


# ---------------- 모델 ----------------
def fit_prior(tr):
    Yt, Dt, Ct = Y[tr], D[tr], CT[tr]
    freq = Yt.mean(0)
    mean = np.array([np.nanmean(Dt[Yt[:, j], j], 0) for j in range(4)])
    combos = pd.Series(df.moved.values[tr]).value_counts().index[0]
    ctm = [pd.Series(Ct[Yt[:, j], j]).loc[lambda s: s.isin(['H', 'W', 'A'])].mode()[0] for j in range(4)]
    return freq, mean, set(combos.split('+')), ctm


def m_freq(tr, te, aug=None):
    freq, mean, combo, ctm = fit_prior(tr)
    order = [L[j] for j in np.argsort(-freq)]
    n = len(te)
    return dict(combo=[combo] * n, rank=[order] * n, pt=np.repeat(mean[None], n, 0),
                cand=[[(l, *mean[L.index(l)]) for l in order]] * n, ct=[ctm] * n)


def m_lowest(tr, te, aug=None):
    """제일 낮은(화면 아래) 팔다리를 올린다"""
    freq, mean, combo, ctm = fit_prior(tr)
    out = dict(combo=[], rank=[], pt=np.repeat(mean[None], len(te), 0), cand=[], ct=[ctm] * len(te))
    for i in te:
        y = np.nan_to_num(A_Y[i], nan=-9)
        order = [L[j] for j in np.argsort(-y)]
        out['combo'].append({order[0]}); out['rank'].append(order)
        out['cand'].append([(l, *mean[L.index(l)]) for l in order])
    return out


def prep_X(tr_df, te_df, cols, fill=True):
    Xtr, Xte = tr_df[cols].values.astype(float), te_df[cols].values.astype(float)
    if fill:
        med = np.nanmedian(Xtr, 0); med = np.where(np.isfinite(med), med, 0)
        Xtr = np.where(np.isfinite(Xtr), Xtr, med); Xte = np.where(np.isfinite(Xte), Xte, med)
    return Xtr, Xte


def train_frame(tr, aug):
    t = df.iloc[tr]
    return pd.concat([t, mirror(t)], ignore_index=True) if aug else t.reset_index(drop=True)


def targets(t):
    Yt = t[[f'y_{l}' for l in L]].values.astype(bool)
    Dt = np.stack([t[[f'y_{l}_dx', f'y_{l}_dy']].values for l in L], 1)
    Ct = t[[f'y_{l}_ct' for l in L]].values
    return Yt, Dt, Ct, t.moved.values


def m_knn(tr, te, cols, k=10, aug=True):
    t = train_frame(tr, aug)
    Yt, Dt, Ct, Mt = targets(t)
    Xtr, Xte = prep_X(t, df.iloc[te], cols)
    sc = StandardScaler().fit(Xtr)
    nn = NearestNeighbors(n_neighbors=k).fit(sc.transform(Xtr))
    _, nb = nn.kneighbors(sc.transform(Xte))
    freq, mean, _, ctm = fit_prior(tr)
    out = dict(combo=[], rank=[], pt=np.zeros((len(te), 4, 2)), cand=[], ct=[])
    for q, ns in enumerate(nb):
        out['combo'].append(set(pd.Series(Mt[ns]).value_counts().index[0].split('+')))
        sc_l = Yt[ns].mean(0) + 1e-3 * freq
        out['rank'].append([L[j] for j in np.argsort(-sc_l)])
        cts = []
        for j in range(4):
            v = Dt[ns][Yt[ns, j], j]; v = v[np.isfinite(v).all(1)]
            out['pt'][q, j] = np.median(v, 0) if len(v) else mean[j]
            c = pd.Series(Ct[ns][Yt[ns, j], j]).loc[lambda s: s.isin(['H', 'W', 'A'])]
            cts.append(c.mode()[0] if len(c) else ctm[j])
        out['ct'].append(cts)
        # 이웃 동작을 그대로 후보로: 같은 팔다리 & 0.3 이내면 한 후보로 합침, 많이 모인 순
        cand = []
        for n_ in ns:
            for j in range(4):
                if not Yt[n_, j] or not np.isfinite(Dt[n_, j]).all(): continue
                p = Dt[n_, j]
                for c in cand:
                    if c[0] == L[j] and np.hypot(*(c[1] / c[2] - p)) <= 0.3: c[1] = c[1] + p; c[2] += 1; break
                else: cand.append([L[j], p.copy(), 1])
        cand.sort(key=lambda c: -c[2])
        out['cand'].append([(c[0], *(c[1] / c[2])) for c in cand] or [(l, *mean[L.index(l)]) for l in out['rank'][-1]])
    return out


HGB = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, random_state=0)


def m_gbm(tr, te, cols, aug=True, return_models=False):
    t = train_frame(tr, aug)
    Yt, Dt, Ct, _ = targets(t)
    Xtr, Xte = prep_X(t, df.iloc[te], cols, fill=False)
    freq, mean, _, ctm = fit_prior(tr)
    prob = np.zeros((len(te), 4)); pt = np.zeros((len(te), 4, 2)); ct = np.empty((len(te), 4), object)
    for j in range(4):
        prob[:, j] = HistGradientBoostingClassifier(**HGB).fit(Xtr, Yt[:, j]).predict_proba(Xte)[:, 1]
        m = Yt[:, j] & np.isfinite(Dt[:, j]).all(1)
        for a in range(2):
            pt[:, j, a] = HistGradientBoostingRegressor(**HGB).fit(Xtr[m], Dt[m, j, a]).predict(Xte)
        mc = Yt[:, j] & np.isin(Ct[:, j], ['H', 'W', 'A'])
        if len(set(Ct[mc, j])) > 1:
            ct[:, j] = HistGradientBoostingClassifier(**HGB).fit(Xtr[mc], Ct[mc, j]).predict(Xte)
        else: ct[:, j] = ctm[j]
    out = dict(combo=[], rank=[], pt=pt, cand=[], ct=list(ct))
    for q in range(len(te)):
        order = np.argsort(-prob[q])
        s = {L[j] for j in range(4) if prob[q, j] > 0.5} or {L[order[0]]}
        out['combo'].append(s); out['rank'].append([L[j] for j in order])
        out['cand'].append([(L[j], *pt[q, j]) for j in order])
    return out


# ---------------- 실행 ----------------
folds = list(GroupKFold(5).split(df, groups=df.video_id))


def cv(fn, **kw):
    return merge([score(fn(tr, te, **kw), te) for tr, te in folds])


res, t0 = {}, time.time()
fmt = lambda m: f"조합 {m['combo']:.1%} | 1순위 {m['top1']:.1%} | 위치오차 {m['err']:.2f} | 후보3 적중@0.3 {m['hit3_03']:.1%} @0.5 {m['hit3_05']:.1%} | 접촉 {m['ct']:.1%}"


CACHE = os.path.join(OUT, 'cache_' + str(len(df)) + '.json')   # 같은 데이터셋이면 끝난 실험은 다시 안 돌림
cache = json.load(open(CACHE, encoding='utf8')) if os.path.exists(CACHE) else {}


def run(name, fn, **kw):
    if name in cache: m = cache[name]
    else:
        m = cv(fn, **kw); cache[name] = {k: float(v) for k, v in m.items()}
        json.dump(cache, open(CACHE, 'w', encoding='utf8'), ensure_ascii=False)
    res[name] = m
    print(f'{name:<34} {fmt(m)}   ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    print(f'samples {len(df)} videos {df.video_id.nunique()} | 5-fold by video\n')
    print('== 실험 0: 규칙 기준선 ==')
    run('0a 가장 흔한 팔다리', m_freq)
    run('0b 제일 낮은 팔다리 올리기', m_lowest)

    print('\n== 실험 9: 피처 묶음 (kNN k=10 / 트리 모델) ==')
    for fs, gs in FSETS.items():
        run(f'kNN  {fs}', m_knn, cols=cols_of(gs))
        run(f'트리 {fs}', m_gbm, cols=cols_of(gs))

    best_knn = max([k for k in res if k.startswith('kNN  ')], key=lambda k: res[k]['hit3_03'])
    best_gbm = max([k for k in res if k.startswith('트리 ')], key=lambda k: res[k]['hit3_03'])
    fsk, fsg = best_knn.split(maxsplit=1)[1], best_gbm.split(maxsplit=1)[1]
    fk, fg = FSETS[fsk], FSETS[fsg]
    print('\n== 실험 1: kNN 이웃 수 (피처', fsk, ') ==')
    for k in (5, 20, 40):
        run(f'kNN k={k}', m_knn, cols=cols_of(fk), k=k)
    print('\n== 좌우 반전 효과 ==')
    run(f'kNN  {fsk} 반전 없음', m_knn, cols=cols_of(fk), aug=False)
    run(f'트리 {fsg} 반전 없음', m_gbm, cols=cols_of(fg), aug=False)

    print('\n== 실험 2: 트리 모델 피처 묶음 중요도 (해당 묶음을 섞었을 때 떨어지는 정도) ==')
    imp = {}
    base_preds = [(m_gbm(tr, te, cols=cols_of(['끝점', '접촉', '관절', '직전동작', '체형·리치'])), te) for tr, te in folds]
    base = merge([score(p, te) for p, te in base_preds])
    rng = np.random.default_rng(0)
    full_cols = cols_of(['끝점', '접촉', '관절', '직전동작', '체형·리치'])
    for g in G:
        rs = []
        for (tr, te) in folds:
            saved = df.loc[te, G[g]].copy()
            perm = rng.permutation(len(te))
            df.loc[te, G[g]] = saved.values[perm]
            rs.append(score(m_gbm(tr, te, cols=full_cols), te))
            df.loc[te, G[g]] = saved.values
        m = merge(rs)
        imp[g] = dict(top1=base['top1'] - m['top1'], hit3_03=base['hit3_03'] - m['hit3_03'], err=m['err'] - base['err'])
        print(f'{g:<8} 1순위 -{imp[g]["top1"]:.1%}  후보3적중 -{imp[g]["hit3_03"]:.1%}  위치오차 +{imp[g]["err"]:.2f}', flush=True)

    print('\n== 실험 10: 학습 곡선 (학습 영상 일부만 사용, 3회 평균) ==')
    lc = {}
    for name, fn, kw in [('kNN', m_knn, dict(cols=cols_of(fk))), ('트리', m_gbm, dict(cols=cols_of(fg)))]:
        for frac in (0.25, 0.5, 0.75, 1.0):
            ms = []
            for seed in range(3 if frac < 1 else 1):
                r = np.random.default_rng(seed)
                rs = []
                for tr, te in folds:
                    vids = df.video_id.values[tr]; u = np.unique(vids)
                    keep = set(r.choice(u, max(2, int(round(len(u) * frac))), replace=False))
                    rs.append(score(fn(tr[np.isin(vids, list(keep))], te, **kw), te))
                ms.append(merge(rs))
            m = {k: np.mean([x[k] for x in ms]) for k in ms[0]}
            lc[f'{name} {frac:.0%}'] = m
            print(f'{name} 학습영상 {frac:>4.0%} (~{int(76 * frac)}개)  {fmt(m)}', flush=True)

    json.dump(dict(results=res, importance=imp, learning_curve=lc, n=len(df), videos=int(df.video_id.nunique())),
              open(os.path.join(OUT, 'results.json'), 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=float)
    print('\nsaved', os.path.join(OUT, 'results.json'), f'({time.time() - t0:.0f}s)')
