"""다음 동작 예측 + 홀드 후보 순위 모델. next_move_color.py의 손으로 정한 점수(λ1) 대신, 후보 (손발, 홀드) 점수를 학습.

후보 특징 (손발 k, 홀드 h; 그 손발이 지금 잡은 홀드는 뺌. 거리 단위 몸통):
  log P(손발) · 예측 위치→홀드 거리(와 제곱) · 문제 색 차이 ΔE/20 · 지금 손발→홀드 거리(팔다리 뻗는 길이)
  위아래(홀드 y − 지금 손발 y, 위가 −) · 좌우(같은 식, 왼쪽 손발은 부호 뒤집어 '바깥쪽'이 +) · 가장 높은 손 대비 높이
  홀드 크기(√넓이) · 다른 손발이 지금 잡고 있는 홀드인가 · 손발 종류(4)
학습: 동작마다 후보 전체에 softmax, 정답 후보(주 손발 × 정답 점이 올라간 홀드)의 확률 합을 키움.
평가: 동작 예측 MLP는 next_move_color와 같은 5-fold 바깥 예측. 순위 모델도 같은 영상 분할 5-fold (시험 영상은 두 단계 모두 안 봄).

  python seg/next_move_rank.py [--cond label|video]
"""
import argparse, json, os
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn
import next_move as N, next_move_holds as NH, next_move_color as NC

HERE = os.path.dirname(os.path.abspath(__file__))
FN = ['logP', '예측거리', '예측거리²', '색차이', '뻗는거리', '위아래', '바깥쪽', '손높이대비', '크기', '다른손발잡음', '왼손', '오른손', '왼발', '오른발']
NOCOLOR = [i for i, n in enumerate(FN) if n != '색차이']


def hold_geo(polys):
    m = [cv2.moments(c) for c in polys]
    cen = np.array([[mm['m10'] / mm['m00'], mm['m01'] / mm['m00']] if mm['m00'] else c.reshape(-1, 2).mean(0) for mm, c in zip(m, polys)])
    return cen, np.sqrt(np.array([cv2.contourArea(c) for c in polys]))


def candidates(r, cond, pm, pd_, H, col, geo):
    """동작 하나 → (후보 특징 [n, F], 정답 여부 [n], (k, h) 목록)"""
    polys, to_ref = H; T = r['torso']; m = r['main']; cen, size = geo
    a0 = N.start_points(r, cond)
    A = to_ref(a0 * T, r['ff']); P = to_ref((a0 + pd_) * T, r['ff'])
    B = to_ref((r['a'][m:m + 1] + r['disp'][m:m + 1]) * T, r['tf'])[0]
    true_on = NH.gaps(B, polys) / T <= NH.ON
    gA = [NH.gaps(A[k], polys) / T for k in range(4)]; cur = np.array([g <= NH.ON for g in gA])
    held = [int(np.argmin(gA[k])) for k in (0, 1) if cur[k].any()] or [int(np.argmin(gA[k])) for k in (2, 3) if cur[k].any()]
    held = [h for h in held if not np.isnan(col[h]).any()]
    dE = np.nan_to_num(np.min([NC.lab_dist(col, col[h]) for h in held], 0), nan=99.0) if held else np.zeros(len(polys))
    top = min(A[0, 1], A[1, 1])
    F, y, kh = [], [], []
    for k in range(4):
        dP = NH.gaps(P[k], polys) / T; side = -1 if k in (0, 2) else 1
        other = cur[[j for j in range(4) if j != k]].any(0)
        for h in np.flatnonzero(~cur[k]):
            F.append([np.log(pm[k] + 1e-9), dP[h], dP[h] ** 2, dE[h] / 20, gA[k][h], (cen[h, 1] - A[k, 1]) / T,
                      side * (cen[h, 0] - A[k, 0]) / T, (cen[h, 1] - top) / T, size[h] / T, other[h]] + list(np.eye(4)[k]))
            y.append(k == m and true_on[h]); kh.append((k, h))
    return np.array(F, np.float32), np.array(y), kh


class Scorer(nn.Module):
    def __init__(self, nin, h):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(nin, h), nn.GELU(), nn.Linear(h, 1)) if h else nn.Linear(nin, 1)

    def forward(self, x): return self.f(x).squeeze(-1)


def pad(S, cols):
    n = max(len(s[0]) for s in S); F = np.zeros((len(S), n, len(cols)), np.float32); Y = np.zeros((len(S), n), bool); M = np.zeros((len(S), n), bool)
    for i, (f, y, _) in enumerate(S): F[i, :len(f)] = f[:, cols]; Y[i, :len(y)] = y; M[i, :len(y)] = True
    return F, Y, M


def fit_rank(S, cols, h, seed, epochs=300):
    S = [s for s in S if s[1].any()]   # 정답 홀드가 검출 안 된 동작은 학습에서 뺌
    F, Y, M = pad(S, cols)
    mu = F[M].mean(0); sd = F[M].std(0) + 1e-6
    torch.manual_seed(seed); net = Scorer(len(cols), h)
    opt = torch.optim.AdamW(net.parameters(), 1e-2 if not h else 3e-3, weight_decay=1e-3)
    Ft, Yt, Mt = torch.tensor((F - mu) / sd), torch.tensor(Y), torch.tensor(M)
    for _ in range(epochs):
        opt.zero_grad(); s = net(Ft).masked_fill(~Mt, -1e9)
        loss = -(torch.logsumexp(s.masked_fill(~Yt, -1e9), 1) - torch.logsumexp(s, 1)).mean()
        loss.backward(); opt.step()
    net.eval()
    def score(f):
        with torch.no_grad(): return net(torch.tensor((f[:, cols] - mu) / sd)).numpy()
    w = net.f.weight.detach().numpy()[0] if not h else None
    return score, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', choices=['label', 'video'], default='label')
    ap.add_argument('--out', default=os.path.join(HERE, 'out', 'next_move_rank'))
    a = ap.parse_args()
    rows = N.load(os.path.join(HERE, 'data', 'labels_all.csv'), os.path.join(HERE, 'data', 'rtmw_full'),
                  r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose')
    nf = pd.read_csv(r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose/index.csv').set_index('video_id').frames
    H, COL, GEO = {}, {}, {}
    for v in {r['vid'] for r in rows}:
        H[v] = NH.load_holds(v, nf[v]); p = os.path.join(NH.SRV, v, 'hold_colors.json')
        COL[v] = np.array(json.load(open(p)), float) if H[v] and os.path.exists(p) else None
        if COL[v] is not None: GEO[v] = hold_geo(H[v][0])
    vids = sorted({r['vid'] for r in rows}); order = np.random.RandomState(123).permutation(len(vids))
    fold_of = {vids[i]: fo for fo in range(5) for i in order[fo::5]}
    V = {'손으로 정한 점수 λ1': None, '순위: 선형': (list(range(len(FN))), 0),
         '순위: 작은 신경망': (list(range(len(FN))), 32), '순위: 작은 신경망, 색 없이': (NOCOLOR, 32)}
    out, W = [], []
    for s in (0, 1, 2):
        S = []   # (특징, 정답, kh, 영상, 폴드)
        for fo in range(5):
            tr = [r for r in rows if fold_of[r['vid']] != fo]; te = [r for r in rows if fold_of[r['vid']] == fo and COL[r['vid']] is not None]
            if not te: continue
            _, pm, pd_ = N.predict(tr, te, a.cond, 'mlp', s, True)
            for i, r in enumerate(te):
                f, y, kh = candidates(r, a.cond, pm[i], pd_[i], H[r['vid']], COL[r['vid']], GEO[r['vid']])
                S.append((f, y, kh, r['vid'], fo))
        for fo in range(5):
            tr_S = [x[:3] for x in S if x[4] != fo]; te_S = [x for x in S if x[4] == fo]
            if not te_S: continue
            scorers = {}
            for name, spec in V.items():
                if spec is None: continue
                scorers[name], w = fit_rank(tr_S, spec[0], spec[1], s)
                if w is not None: W.append(w)
            for f, y, kh, vid, _ in te_S:
                rec = dict(vid=vid, seed=s, upper=bool(y.any()))
                for name in V:
                    sc = (f[:, 0] - f[:, 2] / (2 * 0.5 ** 2) - f[:, 3]) if name not in scorers else scorers[name](f)
                    top = np.argsort(-sc)[:3]
                    rec[name + '@1'] = bool(y[top[0]]); rec[name + '@3'] = bool(y[top].any())
                out.append(rec)
        print(f'seed {s} 끝', flush=True)
    o = pd.DataFrame(out); n = len(o) // 3
    print(f'조건 {a.cond} | 채점 샘플 {n}개, 영상 {o.vid.nunique()}개 | 상한(정답 점이 검출된 홀드 위) {o.upper.mean():.1%}')
    res = {}
    for name in V:
        res[name] = {k: round(float(o[name + k].mean()), 3) for k in ('@1', '@3')}
        print(f'{name:22s} 홀드 적중 @1 {res[name]["@1"]:.1%}  @3 {res[name]["@3"]:.1%}')
    w = np.mean(W, 0)
    print('선형 순위 무게 (특징 표준화 후, +면 그 값이 클수록 우대):')
    for nm, x in sorted(zip(FN, w), key=lambda t: -abs(t[1])): print(f'  {nm:8s} {x:+.2f}')
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(n=n, upper=round(float(o.upper.mean()), 3), results=res, linear_w=dict(zip(FN, np.round(w, 3).tolist()))),
              open(os.path.join(a.out, f'{a.cond}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
