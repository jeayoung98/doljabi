"""다음 동작 예측: 지금 자세(A, 동작 시작 프레임) → 다음에 움직일 손발과 그 손발이 갈 위치(B).

샘플 = 동작 시퀀스 시트(전체 탭) done 행 하나 (prep 동작, 접촉 '?' 있는 동작 제외).
좌표: 손발 끝점 중심이 원점, 단위 = 몸통 길이(어깨 중점~골반 중점, 영상별 RTMW 중앙값), x 오른쪽 +, y 아래 +.

입력 조건
  label : 사람이 찍은 A 끝점(a_pt) + A 접촉(a_ct) + 직전 동작 손발 + RTMW 몸 17점
  video : RTMW 손목·발목을 끝점으로 + 직전 동작 손발 + RTMW 몸 17점 (사람 끝점·접촉 없이)
정답
  combo     움직인 손발 조합 (11종: 1개 4 + 2개 6 + 3개 이상)
  main      주 손발 = 움직인 손발 중 끝점이 가장 많이 옮겨간 것
  disp      주 손발 끝점 이동 (b_pt - a_pt, 몸통 길이 단위)
지표 (영상 단위 5-fold, 시드 3)
  combo@1/@3, main@1, 위치 오차 중앙(주 손발을 맞혔다고 칠 때), 적중@1/@3 = 후보 (손발, 위치) 중 하나가 손발이 맞고 위치가 0.3 몸통 안

  python seg/next_move.py [--cond label|video] [--no-flip]
"""
import argparse, itertools, json, os
import numpy as np, pandas as pd, torch, torch.nn as nn
import train_seg as S

HERE = os.path.dirname(os.path.abspath(__file__))
L4 = ['lh', 'rh', 'lf', 'rf']; SWAP = [1, 0, 3, 2]
CT = 'HWA'
COMBOS = [c for n in (1, 2) for c in itertools.combinations(range(4), n)] + ['3+']
HIT = 0.3


def combo_id(m):
    on = tuple(i for i in range(4) if m[i])
    return COMBOS.index(on) if len(on) <= 2 else len(COMBOS) - 1


def parse_pt(s):
    """'x,y|x,y|x,y|x,y' → (4,2) 화면 비율. 허공(A) 접촉은 점이 비어 있음 → NaN"""
    p = (str(s).split('|') + [''] * 4)[:4]
    return np.array([[float(v) for v in q.split(',')] if ',' in q else [np.nan, np.nan] for q in p])


def load(labels_csv, rtmw_dir, pose_dir):
    d = pd.read_csv(labels_csv); d = d[(d.status == 'done') & (d.move_type == 'move')].copy()
    for k in L4: d[k] = d[k].astype(str).str.upper().eq('TRUE')
    d = d[~d.a_ct.astype(str).str.contains(r'\?') & ~d.b_ct.astype(str).str.contains(r'\?')]
    ix = pd.read_csv(os.path.join(pose_dir, 'index.csv')).set_index('video_id')
    rows = []
    for vid, g in d.groupby('video_id'):
        z = np.load(os.path.join(rtmw_dir, vid + '.npz')); W, H = int(z['width']), int(z['height'])
        kp = z['kps'][:, :17].astype(float); fr = z['frame']
        torso = np.median(np.linalg.norm(kp[:, [5, 6]].mean(1) - kp[:, [11, 12]].mean(1), axis=1))
        def pose(f):   # 동작 시작 ±3프레임 중앙값 (없으면 가장 가까운 프레임)
            m = np.abs(fr - f) <= 3
            return np.median(kp[m], 0) if m.any() else kp[np.argmin(np.abs(fr - f))]
        g = g.sort_values(['attempt_id', 'move_no'])
        prev = {}
        for r in g.itertuples():
            m = np.array([getattr(r, k) for k in L4])
            a, b = parse_pt(r.a_pt) * [W, H], parse_pt(r.b_pt) * [W, H]
            a = np.where(np.isnan(a), pose(r.from_frame)[S.END], a)   # 허공 손발은 RTMW 손목·발목으로 채움
            b = np.where(np.isnan(b), pose(r.to_frame)[S.END], b)
            dd = np.linalg.norm(b - a, axis=1); main = int(np.argmax(np.where(m, dd, -1)))
            rows.append(dict(vid=vid, attempt=r.attempt_id, a=a / torso, disp=(b - a) / torso, moved=m, main=main,
                             combo=combo_id(m), act=r.a_ct, bct=r.b_ct, prev=prev.get(r.attempt_id, np.zeros(4)),
                             has_prev=float(r.attempt_id in prev), pose=pose(r.from_frame) / torso,
                             torso=torso, ff=int(r.from_frame), tf=int(r.to_frame)))
            prev[r.attempt_id] = m.astype(float)
    return rows


def feats(r, cond, flip=False):
    pose = r['pose'].copy(); a = r['a'].copy(); act = r['act']; prev = r['prev'].copy()
    if flip:
        pose = pose[S.FLIP]; pose[:, 0] *= -1; a = a[SWAP]; a[:, 0] *= -1; act = ''.join(act[i] for i in SWAP); prev = prev[SWAP]
    ends = a if cond == 'label' else pose[S.END]
    c = ends.mean(0)
    f = [(ends - c).ravel(), (pose - c).ravel(), prev, [r['has_prev']]]
    if cond == 'label': f.append(np.array([[ch == x for x in CT] for ch in act], float).ravel())
    return np.concatenate(f).astype(np.float32)


def start_points(r, cond):
    """지금(A) 손발 끝점, 몸통 단위 화면 좌표. label = 사람이 찍은 점, video = RTMW 손목·발목 (사람 입력 없음)"""
    return r['a'] if cond == 'label' else r['pose'][S.END]


def targets(r, flip=False):
    m, main, disp = r['moved'], r['main'], r['disp'].copy()
    if flip: m = m[SWAP]; main = SWAP[main]; disp = disp[SWAP]; disp[:, 0] *= -1
    return combo_id(m), main, disp[main], disp


class Net(nn.Module):
    def __init__(self, nin, h):
        super().__init__()
        body = nn.Sequential(nn.Linear(nin, h), nn.GELU(), nn.Dropout(0.3)) if h else nn.Identity()
        k = h or nin
        self.body, self.combo, self.main, self.disp = body, nn.Linear(k, len(COMBOS)), nn.Linear(k, 4), nn.Linear(k, 8)

    def forward(self, x):
        z = self.body(x); return self.combo(z), self.main(z), self.disp(z).view(-1, 4, 2)


def fit(X, yc, ym, yd, md, h, seed, epochs=500):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd); yc, ym, yd, md = map(torch.tensor, (yc, ym, yd, md))
    net = Net(X.shape[1], h); opt = torch.optim.AdamW(net.parameters(), 1e-2 if not h else 3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        net.train(); opt.zero_grad(); c, m, d = net(Xt)
        loss = nn.functional.cross_entropy(c, yc) + nn.functional.cross_entropy(m, ym) \
            + (nn.functional.smooth_l1_loss(d, yd, reduction='none').sum(-1) * md).sum() / md.sum()   # 이동은 움직인 손발만
        loss.backward(); opt.step()
    net.eval()
    def pred(F):
        with torch.no_grad():
            c, m, d = net(torch.tensor((F - mu) / sd)); return c.softmax(1).numpy(), m.softmax(1).numpy(), d.numpy()
    return pred


def predict(tr, te, cond, method, seed, flip):
    """학습 → 시험 샘플마다 (조합 확률, 주 손발 확률, 손발별 이동 예측)"""
    Xtr, YC, YM, YD, MD = [], [], [], [], []
    for r in tr:
        for fl in ((False, True) if flip else (False,)):
            Xtr.append(feats(r, cond, fl)); c, m, _, dall = targets(r, fl); YC.append(c); YM.append(m); YD.append(dall)
            MD.append(np.array(r['moved'][SWAP] if fl else r['moved'], np.float32))
    Xtr, YC, YM, YD, MD = np.stack(Xtr), np.array(YC, np.int64), np.array(YM, np.int64), np.stack(YD).astype(np.float32), np.stack(MD)
    Xte = np.stack([feats(r, cond) for r in te])
    if method == 'rule':   # 기준선: 가장 흔한 조합/주 손발, 손발별 평균 이동
        pc = np.tile(np.bincount(YC, minlength=len(COMBOS)) / len(YC), (len(te), 1)); pm = np.tile(np.bincount(YM, minlength=4) / len(YM), (len(te), 1))
        mean_d = np.stack([YD[YM == k, k].mean(0) for k in range(4)]); pd_ = np.tile(mean_d, (len(te), 1, 1))
    elif method == 'knn':
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; A, B = (Xtr - mu) / sd, (Xte - mu) / sd
        nn_ = np.argsort(((B[:, None] - A[None]) ** 2).sum(-1), 1)[:, :10]
        pc = np.stack([np.bincount(YC[n], minlength=len(COMBOS)) / 10 for n in nn_]); pm = np.stack([np.bincount(YM[n], minlength=4) / 10 for n in nn_])
        pd_ = np.stack([[YD[n][YM[n] == k, k].mean(0) if (YM[n] == k).any() else YD[YM == k, k].mean(0) for k in range(4)] for n in nn_])
    else:
        pc, pm, pd_ = fit(Xtr, YC, YM, YD, MD, 0 if method == 'linear' else 64, seed)(Xte)
    return pc, pm, pd_


def evaluate(tr, te, cond, method, seed, flip):
    pc, pm, pd_ = predict(tr, te, cond, method, seed, flip)
    out = []
    for i, r in enumerate(te):
        c, m, dtrue, _ = targets(r)
        top = np.argsort(-pm[i])[:3]
        err = np.linalg.norm(pd_[i, m] - dtrue)
        hits = [k == m and np.linalg.norm(pd_[i, k] - dtrue) < HIT for k in top]
        out.append(dict(c1=np.argmax(pc[i]) == c, c3=c in np.argsort(-pc[i])[:3], m1=top[0] == m, err=err, h1=hits[0], h3=any(hits)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', default=os.path.join(HERE, 'data', 'labels_all.csv'))
    ap.add_argument('--rtmw-dir', default=os.path.join(HERE, 'data', 'rtmw_full'))
    ap.add_argument('--pose-dir', default=r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose')
    ap.add_argument('--cond', choices=['label', 'video'], default='label')
    ap.add_argument('--no-flip', action='store_true', help='좌우 뒤집기 증강 끄기')
    ap.add_argument('--out', default=os.path.join(HERE, 'out', 'next_move'))
    a = ap.parse_args()
    rows = load(a.labels, a.rtmw_dir, a.pose_dir)
    vids = sorted({r['vid'] for r in rows}); order = np.random.RandomState(123).permutation(len(vids))
    print(f'조건 {a.cond} | 샘플 {len(rows)}개, 영상 {len(vids)}개, 시도 {len({r["attempt"] for r in rows})}개 | 좌우 뒤집기 {"끔" if a.no_flip else "켬"}', flush=True)
    res = {}
    for method in ['rule', 'knn', 'linear', 'mlp']:
        outs = []
        for fo in range(5):
            te_v = {vids[i] for i in order[fo::5]}
            tr = [r for r in rows if r['vid'] not in te_v]; te = [r for r in rows if r['vid'] in te_v]
            for s in ((0,) if method in ('rule', 'knn') else (0, 1, 2)):
                outs += evaluate(tr, te, a.cond, method, s, not a.no_flip)
        o = pd.DataFrame(outs)
        res[method] = {k: round(float(o[k].mean() if k != 'err' else o[k].median()), 3) for k in ['c1', 'c3', 'm1', 'err', 'h1', 'h3']}
        print(f'{method:6s}', res[method], flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(cond=a.cond, flip=not a.no_flip, n=len(rows), results=res), open(os.path.join(a.out, f'results_{a.cond}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
