# 실험 10 기록용 스크립트: python seg/exp_combo.py (seg 폴더에서 실행)
"""RTMW, 104개: 틀린 유형 나누기 + 조합 디코딩 비교 (독립 0.5 / 조합 확률 / 조합 확률+빈도 / 조합 직접 분류)"""
import sys, itertools, collections, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '.')
import train_seg as S, limb_model as L
P = r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose'
vids = [v for v in S.load_all('data/labels_all.csv', P, pose='rtmw', rtmw_dir='data/rtmw_full') if v['auto']]
for v in vids: v['segs'] = L.segments(v)
C = [np.array(c, float) for c in itertools.product([0, 1], repeat=4) if any(c)]
NAME = ['+'.join(k for k, o in zip(S.LIMBS, c) if o) for c in C]
cid = lambda y: next(i for i, c in enumerate(C) if (c == y).all())

def fit_joint(segs, seed=0, epochs=600):
    torch.manual_seed(seed)
    X = np.stack([f.ravel() for *_, f, y in segs if y is not None]); Y = np.array([cid(y) for *_, y in segs if y is not None])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = nn.Linear(X.shape[1], len(C)); opt = torch.optim.AdamW(net.parameters(), 1e-2, weight_decay=1e-2)
    Xt, Yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(Y, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad(); nn.functional.cross_entropy(net(Xt), Yt).backward(); opt.step()
    return lambda f: torch.log_softmax(net(torch.tensor(((f.ravel() - mu) / sd)[None], dtype=torch.float32)), 1)[0].detach().numpy()

def ll(p):  # 조합별 로그우도 (손발 독립 확률로)
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.array([np.sum(c * np.log(p) + (1 - c) * np.log(1 - p)) for c in C])

order = np.random.RandomState(123).permutation(len(vids))
dec = {'indep_0.5': np.zeros(5), 'combo_a0': np.zeros(5), 'combo_a0.5': np.zeros(5), 'combo_a1': np.zeros(5), 'joint': np.zeros(5), 'joint+indep': np.zeros(5)}
err = collections.Counter(); seeds = (0, 1, 2)
for fo in range(5):
    te = [vids[i] for i in order[fo::5]]; tr = [vids[i] for i in order if i not in set(order[fo::5])]
    trs = [x for v in tr for x in v['segs']]
    cnt = np.ones(len(C)); [cnt.__setitem__(cid(y), cnt[cid(y)] + 1) for *_, y in trs if y is not None]; lp = np.log(cnt / cnt.sum())
    for s in seeds:
        pred = L.fit(trs, s); jp = fit_joint(trs, s)
        for v in te:
            P4 = [pred(ft) for *_, ft, _ in v['segs']]; J = [jp(ft) for *_, ft, _ in v['segs']]
            segs = lambda labs: [(a, b, l) for (a, b, *_), l in zip(v['segs'], labs)]
            dec['indep_0.5'] += S.score(v['rows'], segs([L.label(p) for p in P4]), v['fps'])
            for a in (0, 0.5, 1): dec[f'combo_a{a:g}'] += S.score(v['rows'], segs([NAME[int(np.argmax(ll(p) + a * lp))] for p in P4]), v['fps'])
            dec['joint'] += S.score(v['rows'], segs([NAME[int(np.argmax(j))] for j in J]), v['fps'])
            dec['joint+indep'] += S.score(v['rows'], segs([NAME[int(np.argmax(j + ll(p)))] for j, p in zip(J, P4)]), v['fps'])
            if s == 0:   # 틀린 유형 (독립 0.5 기준)
                lab = [L.label(p) for p in P4]
                for _, r in v['rows'].iterrows():
                    truth = '+'.join(k for k in S.LIMBS if r[k])
                    if not truth: continue
                    mid = (r['from_frame'] + r['to_frame']) / 2
                    k = [i for i, x in enumerate(v['segs']) if x[0] <= mid < x[1]]
                    if not k: err['자동 구간 없음'] += 1; continue
                    y = v['segs'][k[0]][4]; oracle = '+'.join(kk for kk, o in zip(S.LIMBS, y) if o) if y is not None else ''
                    p, t = set(lab[k[0]].split('+')), set(truth.split('+'))
                    if oracle != truth: err['경계 탓 (천장 밖)'] += 1
                    elif p == t: err['맞음'] += 1
                    elif p < t: err['개수 부족 (일부만 고름)'] += 1
                    elif p > t: err['개수 초과 (더 고름)'] += 1
                    elif len(p) == len(t): err['다른 손발 고름 (개수는 맞음)'] += 1
                    else: err['다른 손발 + 개수 틀림'] += 1
n = sum(err.values()); print('틀린 유형 (독립 0.5, 시드 0):', {k: f'{c / n:.1%}' for k, c in err.most_common()})
for k, t in dec.items(): print(f'{k:12s}', S.summary(t)['limb'])
