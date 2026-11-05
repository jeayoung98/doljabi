"""잘 된 설정 합치기: 기준점 = 사람이 찍은 끝점 중심 + 직전동작 입력 + 위치는 MDN(후보 여러 곳), 팔다리는 트리.
신경망은 시작값에 따라 흔들리므로 3번(seed 0·1·2) 돌려 평균 ± 표준편차로 보고.
사용: python scripts/nm_combined.py   (결과: out/nextmove/results_combined.json)
"""
import os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import nm_experiments as E
import nm_experiments2 as X
from sklearn.ensemble import HistGradientBoostingClassifier

E.df.loc[:, :] = X.recenter(E.df.copy())          # 기준점: YOLO 골반 → 끝점 중심
E.CACHE = os.path.join(E.OUT, f'cache3_{len(E.df)}.json')
E.cache = json.load(open(E.CACHE, encoding='utf8')) if os.path.exists(E.CACHE) else {}
F4, F5 = E.cols_of(E.FSETS['④ +직전동작']), E.cols_of(E.FSETS['⑤ +체형·리치'])
t0 = time.time()


def tree_prob(tr, te, cols):
    t = E.train_frame(tr, True)
    Yt = t[[f'y_{l}' for l in E.L]].values.astype(bool)
    Xtr, Xte = E.prep_X(t, E.df.iloc[te], cols, fill=False)
    return np.stack([HistGradientBoostingClassifier(**E.HGB).fit(Xtr, Yt[:, j]).predict_proba(Xte)[:, 1] for j in range(4)], 1)


def show(name, ms):
    keys = ['top1', 'combo', 'err', 'hit3_03', 'hit3_05', 'ct']
    m = {k: np.mean([x[k] for x in ms]) for k in keys}
    s = {k: np.std([x[k] for x in ms]) for k in keys}
    E.res[name] = dict(m, **{k + '_sd': v for k, v in s.items()}, runs=len(ms))
    pm = (lambda k, pct=True: (f'{m[k]:.1%}' if pct else f'{m[k]:.2f}') + (f'±{s[k]:.1%}' if pct else f'±{s[k]:.2f}') if len(ms) > 1 else
          (f'{m[k]:.1%}' if pct else f'{m[k]:.2f}'))
    print(f"{name:<30} 1순위 {pm('top1')} | 조합 {pm('combo')} | 위치오차 {pm('err', False)} | "
          f"후보3 적중@0.3 {pm('hit3_03')} @0.5 {pm('hit3_05')} | 접촉 {pm('ct')}   ({time.time() - t0:.0f}s)", flush=True)


def runs(name, fn, seeds=(0,), **kw):
    ms = []
    for sd in seeds:
        key = f'{name} seed{sd}'
        E.run(key, fn, **(dict(kw, seed=sd) if fn is X.m_nn else kw))
        ms.append(E.res[key])
    show(name, ms)


if __name__ == '__main__':
    print(f'samples {len(E.df)} videos {E.df.video_id.nunique()} | 기준점 = 끝점 중심\n')
    runs('트리 ④', E.m_gbm, cols=F4)
    runs('MDN ④', X.m_nn, seeds=(0, 1, 2), cols=F4, kind='mdn', K=3)
    runs('트리(팔다리)+MDN(위치) ④', X.m_nn, seeds=(0, 1, 2), cols=F4, kind='mdn', K=3, prob_fn=tree_prob)
    runs('트리+MDN ⑤ (+체형)', X.m_nn, seeds=(0, 1, 2), cols=F5, kind='mdn', K=3, prob_fn=tree_prob)
    runs('트리+MDN ④ 후보곳 5', X.m_nn, seeds=(0, 1, 2), cols=F4, kind='mdn', K=5, prob_fn=tree_prob)
    json.dump({k: v for k, v in E.res.items() if 'seed' not in k}, open(os.path.join(E.OUT, 'results_combined.json'), 'w', encoding='utf8'),
              ensure_ascii=False, indent=1, default=float)
    print('saved results_combined.json')
