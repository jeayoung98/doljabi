"""다음 동작 추천 실험 3·4·5·6·7 + YOLO 골반 영향 확인. 데이터·채점·fold는 nm_experiments.py와 같음.

3 모델 비교: 랜덤포레스트 / 로지스틱+Ridge / SVM  (트리 모델과 같은 입력)
4 확실도: 팔다리는 트리, 위치는 가우시안 프로세스 → 예측 표준편차가 큰 동작이 실제로 더 틀리는지
5 MLP: 팔다리(4) + 위치(4×2) + 접촉(4×3) 한 망
6 격자 분류: 위치를 8×8 칸 분류로 → (팔다리, 칸) 확률 상위 3개가 후보
7 MDN: 팔다리마다 가우시안 3개 혼합 → (팔다리, 성분) 확률 상위 3개가 후보
9+ 골반 대신 사람이 찍은 끝점 중심을 기준점으로 (YOLO 골반 오차 영향 확인)
사용: python scripts/nm_experiments2.py
"""
import os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import torch
import nm_experiments as E
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

torch.set_num_threads(4)
L, df, OUT = E.L, E.df, E.OUT
E.CACHE = os.path.join(OUT, f'cache2_{len(df)}.json')
E.cache = json.load(open(E.CACHE, encoding='utf8')) if os.path.exists(E.CACHE) else {}
COLS = E.cols_of(E.FSETS['④ +직전동작'])   # 트리 모델에서 후보3 적중이 가장 높았던 입력
t0 = time.time()


def report(name):
    m = E.res[name]
    print(f'{name:<30} {E.fmt(m)}   ({time.time() - t0:.0f}s)', flush=True)


def run(name, fn, **kw):
    E.run(name, fn, **kw); report(name)


# ---------- 3. scikit-learn 모델 공통 ----------
def m_sk(tr, te, cols, clf, reg):
    t = E.train_frame(tr, True)
    Yt, Dt, Ct, _ = E.targets(t)
    Xtr, Xte = E.prep_X(t, df.iloc[te], cols)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    _, mean, _, ctm = E.fit_prior(tr)
    prob = np.zeros((len(te), 4)); pt = np.zeros((len(te), 4, 2)); ct = np.empty((len(te), 4), object)
    for j in range(4):
        prob[:, j] = clf().fit(Xtr, Yt[:, j]).predict_proba(Xte)[:, 1]
        m = Yt[:, j] & np.isfinite(Dt[:, j]).all(1)
        for a in range(2): pt[:, j, a] = reg().fit(Xtr[m], Dt[m, j, a]).predict(Xte)
        mc = Yt[:, j] & np.isin(Ct[:, j], ['H', 'W', 'A'])
        ct[:, j] = clf().fit(Xtr[mc], Ct[mc, j]).predict(Xte) if len(set(Ct[mc, j])) > 1 else ctm[j]
    return pack(prob, pt, ct)


def pack(prob, pt, ct, cand=None):
    out = dict(combo=[], rank=[], pt=pt, cand=[], ct=list(ct))
    for q in range(len(prob)):
        order = np.argsort(-prob[q])
        out['combo'].append({L[j] for j in range(4) if prob[q, j] > 0.5} or {L[order[0]]})
        out['rank'].append([L[j] for j in order])
        out['cand'].append(cand[q] if cand is not None else [(L[j], *pt[q, j]) for j in order])
    return out


# ---------- 4. 가우시안 프로세스 (위치 + 불확실성) ----------
GP_STD = {}


def m_gp(tr, te, cols):
    base = E.m_gbm(tr, te, cols=cols)          # 팔다리·접촉은 트리 모델
    t = E.train_frame(tr, True)
    Yt, Dt, _, _ = E.targets(t)
    Xtr, Xte = E.prep_X(t, df.iloc[te], cols)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    pt = np.zeros((len(te), 4, 2)); sd = np.zeros((len(te), 4))
    for j in range(4):
        m = Yt[:, j] & np.isfinite(Dt[:, j]).all(1)
        k = ConstantKernel(1.0) * RBF(length_scale=np.sqrt(Xtr.shape[1])) + WhiteKernel(0.3)
        gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(Xtr[m], Dt[m, j])
        mu, s = gp.predict(Xte, return_std=True)
        pt[:, j] = mu; sd[:, j] = np.mean(s, 1) if s.ndim == 2 else s
    for q, i in enumerate(te): GP_STD[i] = (sd[q], pt[q])
    base['pt'] = pt
    base['cand'] = [[(l, *pt[q, L.index(l)]) for l in base['rank'][q]] for q in range(len(te))]
    return base


# ---------- 5·6·7. 신경망 ----------
GX, GY = np.linspace(-2.0, 2.0, 9), np.linspace(-2.5, 1.5, 9)   # 8×8 칸 (0.5 몸통 간격)
CTS = ['H', 'W', 'A']


def cell_of(d):
    cx = np.clip(np.searchsorted(GX, d[..., 0]) - 1, 0, 7); cy = np.clip(np.searchsorted(GY, d[..., 1]) - 1, 0, 7)
    return cy * 8 + cx


class Net(torch.nn.Module):
    def __init__(self, n_in, head, h=128, p=0.2):
        super().__init__()
        self.trunk = torch.nn.Sequential(torch.nn.Linear(n_in, h), torch.nn.ReLU(), torch.nn.Dropout(p),
                                         torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Dropout(p))
        self.limb = torch.nn.Linear(h, 4); self.ct = torch.nn.Linear(h, 12); self.pos = torch.nn.Linear(h, head)

    def forward(self, x):
        z = self.trunk(x); return self.limb(z), self.ct(z).view(-1, 4, 3), self.pos(z)


def m_nn(tr, te, cols, kind='reg', K=3, epochs=400, seed=0, prob_fn=None):
    """prob_fn(tr, te, cols): 팔다리 확률을 다른 모델(예: 트리)에서 받아 후보 순위에 씀"""
    torch.manual_seed(seed); np.random.seed(seed)
    t = E.train_frame(tr, True)
    Yt, Dt, Ct, _ = E.targets(t)
    Xtr, Xte = E.prep_X(t, df.iloc[te], cols)
    sc = StandardScaler().fit(Xtr)
    X = torch.tensor(sc.transform(Xtr), dtype=torch.float32); Xq = torch.tensor(sc.transform(Xte), dtype=torch.float32)
    Yl = torch.tensor(Yt, dtype=torch.float32)
    ok = torch.tensor(Yt & np.isfinite(Dt).all(2))                      # n,4 위치 정답 있음
    Dn = torch.tensor(np.nan_to_num(Dt), dtype=torch.float32)
    ctid = np.array([[CTS.index(c) if c in CTS else -1 for c in row] for row in Ct])
    Cm = torch.tensor(Yt & (ctid >= 0)); Ci = torch.tensor(np.maximum(ctid, 0))
    head = {'reg': 8, 'grid': 4 * 64, 'mdn': 4 * K * 5}[kind]
    net = Net(X.shape[1], head)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    cells = torch.tensor(cell_of(np.nan_to_num(Dt)))
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        xb = X + 0.05 * torch.randn_like(X)
        lg, cg, pg = net(xb)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, Yl)
        if Cm.any(): loss = loss + torch.nn.functional.cross_entropy(cg[Cm], Ci[Cm])
        if kind == 'reg':
            loss = loss + torch.nn.functional.smooth_l1_loss(pg.view(-1, 4, 2)[ok], Dn[ok])
        elif kind == 'grid':
            loss = loss + torch.nn.functional.cross_entropy(pg.view(-1, 4, 64)[ok], cells[ok])
        else:
            p = pg.view(-1, 4, K, 5)[ok]                                # logit π, μx, μy, log σx, log σy
            lpi = torch.log_softmax(p[..., 0], -1); mu = p[..., 1:3]; ls = p[..., 3:5].clamp(-4, 2)
            d = Dn[ok][:, None, :]
            ll = -0.5 * (((d - mu) / ls.exp()) ** 2).sum(-1) - ls.sum(-1) - np.log(2 * np.pi)
            loss = loss - torch.logsumexp(lpi + ll, -1).mean()
        loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        lg, cg, pg = net(Xq)
    prob = torch.sigmoid(lg).numpy() if prob_fn is None else prob_fn(tr, te, cols)
    ct = np.array(CTS)[cg.argmax(-1).numpy()]
    if kind == 'reg':
        pt = pg.view(-1, 4, 2).numpy(); return pack(prob, pt, ct)
    cand, pt = [], np.zeros((len(te), 4, 2))
    if kind == 'grid':
        # 칸 중심 대신 학습 데이터에서 그 칸에 들어간 실제 이동량의 평균
        okn = ok.numpy(); cn = cells.numpy()
        cen = np.zeros((4, 64, 2))
        for j in range(4):
            for c in range(64):
                v = Dt[okn[:, j] & (cn[:, j] == c), j]
                cen[j, c] = v.mean(0) if len(v) else [(GX[c % 8] + GX[c % 8 + 1]) / 2, (GY[c // 8] + GY[c // 8 + 1]) / 2]
        pc = torch.softmax(pg.view(-1, 4, 64), -1).numpy()
        for q in range(len(te)):
            s = prob[q][:, None] / max(prob[q].sum(), 1e-6) * pc[q]
            top = np.argsort(-s.ravel())[:3]
            cand.append([(L[k // 64], *cen[k // 64, k % 64]) for k in top])
            for j in range(4): pt[q, j] = cen[j, pc[q, j].argmax()]
    else:
        p = pg.view(-1, 4, K, 5).numpy()
        pi = np.exp(p[..., 0] - p[..., 0].max(-1, keepdims=True)); pi /= pi.sum(-1, keepdims=True)
        for q in range(len(te)):
            s = prob[q][:, None] / max(prob[q].sum(), 1e-6) * pi[q]
            top = np.argsort(-s.ravel())[:3]
            cand.append([(L[k // K], *p[q, k // K, k % K, 1:3]) for k in top])
            for j in range(4): pt[q, j] = p[q, j, pi[q, j].argmax(), 1:3]
    out = pack(prob, pt, ct, cand)
    out['prob'], out['ctp'] = prob, torch.softmax(cg, -1).numpy()           # 팔다리 확률, 접촉(H/W/A) 확률
    if kind == 'mdn': out['mix'] = (pi, p[..., 1:3])                         # 팔다리별 위치 후보 K개의 확률·위치
    return out


# ---------- 9+. 기준점: YOLO 골반 → 사람이 찍은 끝점 중심 ----------
def recenter(d):
    d = d.copy()
    for a in 'xy':
        c = np.nanmean(d[[f'a_{l}_{a}' for l in L]].values, 1)
        for col in [f'a_{l}_{a}' for l in L] + [x for x in d.columns if x.startswith('j_') and x.endswith('_' + a)]:
            d[col] = d[col] - c
    return d


if __name__ == '__main__':
    print(f'samples {len(df)} | 입력 ④ 끝점+접촉+관절+직전동작\n')
    print('== 실험 3: 모델 비교 (같은 입력) ==')
    E.res.update({k: v for k, v in json.load(open(os.path.join(OUT, f'cache_{len(df)}.json'), encoding='utf8')).items()
                  if k in ('트리 ④ +직전동작', 'kNN  ④ +직전동작')})
    report('트리 ④ +직전동작'); report('kNN  ④ +직전동작')
    run('랜덤포레스트', m_sk, cols=COLS, clf=lambda: RandomForestClassifier(300, min_samples_leaf=5, n_jobs=4, random_state=0),
        reg=lambda: RandomForestRegressor(300, min_samples_leaf=5, n_jobs=4, random_state=0))
    run('로지스틱 + Ridge', m_sk, cols=COLS, clf=lambda: LogisticRegression(C=0.3, max_iter=2000), reg=lambda: Ridge(10))
    run('SVM (RBF)', m_sk, cols=COLS, clf=lambda: SVC(C=1, probability=True, random_state=0), reg=lambda: SVR(C=1))

    print('\n== 실험 5·6·7: 신경망 ==')
    run('5 MLP (위치 회귀)', m_nn, cols=COLS, kind='reg')
    run('6 MLP + 격자 8×8', m_nn, cols=COLS, kind='grid')
    run('7 MDN (성분 3개)', m_nn, cols=COLS, kind='mdn', K=3)

    print('\n== 9+: 기준점 바꾸기 (YOLO 골반 → 사람 끝점 중심) ==')
    orig = df.copy()
    for fs in ('② +접촉', '④ +직전동작'):
        E.df.loc[:, :] = recenter(orig)
        run(f'트리 {fs} 끝점중심', E.m_gbm, cols=E.cols_of(E.FSETS[fs]))
        run(f'kNN  {fs} 끝점중심', E.m_knn, cols=E.cols_of(E.FSETS[fs]))
        E.df.loc[:, :] = orig

    print('\n== 실험 4: 확실도 (가우시안 프로세스) ==')
    rs = [(E.score(m_gp(tr, te, cols=COLS), te), te) for tr, te in E.folds]
    E.res['4 트리+GP'] = E.merge([r for r, _ in rs]); report('4 트리+GP')
    # 위치 정답이 있는 (동작, 팔다리)별: 예측 표준편차 vs 실제 오차
    sds, errs = [], []
    for i, (sd, pt) in GP_STD.items():
        for j in range(4):
            if E.Y[i, j] and np.isfinite(E.D[i, j]).all():
                sds.append(sd[j]); errs.append(np.linalg.norm(pt[j] - E.D[i, j]))
    sds, errs = np.array(sds), np.array(errs)
    lo = sds <= np.median(sds)
    rho = pd.Series(sds).corr(pd.Series(errs), method='spearman')
    unc = dict(rho=rho, err_low=np.median(errs[lo]), err_high=np.median(errs[~lo]),
               hit_low=np.mean(errs[lo] <= 0.3), hit_high=np.mean(errs[~lo] <= 0.3), n=len(errs))
    E.res['4 확실도'] = unc
    print(f"  확실한 절반: 오차 중앙값 {unc['err_low']:.2f}, 0.3 이내 {unc['hit_low']:.1%} | "
          f"불확실한 절반: 오차 {unc['err_high']:.2f}, 0.3 이내 {unc['hit_high']:.1%} | 순위상관 {rho:.2f} (n={len(errs)})")
    json.dump(E.res, open(os.path.join(OUT, 'results2.json'), 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=float)
