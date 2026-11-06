"""동작 분할 모델: YOLO-pose 뼈대 → 프레임마다 (동작 경계, 움직인 손발 4개).

라벨 = 시트 「주하」 탭 CSV (status=done 영상만). 평가 = 영상 단위 5-fold.
비교 기준 = 라벨 툴의 자동 분할(auto_moves 열), 같은 채점 함수로 계산.

  python seg/train_seg.py                 # 5-fold CV + 기준선 비교
  python seg/train_seg.py --curve         # + 학습 영상 수별 점수 곡선
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
LIMBS = ['lh', 'rh', 'lf', 'rf']
KP = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
      'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
FLIP = [KP.index(k.replace('l_', 'X').replace('r_', 'l_').replace('X', 'r_')) for k in KP]  # 좌우 뒤집기 짝
END = [KP.index(k) for k in ['l_wrist', 'r_wrist', 'l_ankle', 'r_ankle']]
FPS = 30            # 모든 영상을 ~30fps로 맞춤
TOL_S = 0.2         # 경계가 ±0.2초 안이면 맞힌 것
RTMW_ENDS = 'body'  # RTMW 손발 끝: body = 손목·발목, hand / foot / both = 손가락·발가락 중심으로 바꿈


# ---------- 데이터 ----------
def load_video(pose_csv, fps, w, h):
    d = pd.read_csv(pose_csv)
    step = max(1, round(fps / FPS))
    d = d.iloc[::step]
    xy = np.stack([np.stack([d[k + '_x'] / w, d[k + '_y'] / h], -1) for k in KP], 1)  # T,17,2 (화면 비율)
    cf = np.stack([d[k + '_conf'] for k in KP], 1).astype(float)
    return fill(xy, cf), np.nan_to_num(cf), d['frame'].to_numpy(), step


def fill(xy, cf):
    xy[(np.nan_to_num(cf) < 0.3)] = np.nan
    for j in range(xy.shape[1]):              # 못 믿는 점·빈 프레임은 앞뒤 값으로 채움
        for c in range(2):
            xy[:, j, c] = pd.Series(xy[:, j, c]).interpolate(limit_direction='both').to_numpy()
    return np.nan_to_num(xy, nan=0.5)


def load_rtmw(npz):
    """유진 RTMW-l 결과(.npz, 133점) → COCO 17점. 라벨 구간만 들어 있음, 60fps는 이미 step=2"""
    z = np.load(npz)
    keep = slice(None)
    if 'step' in z.files: step = int(z['step'])
    else:   # seg/server/seg_rtmw.py 결과(영상 전체, RTMW-x): 라벨 툴 YOLO와 같은 프레임 → 60fps면 여기서 솎음
        step = max(1, round(float(z['fps']) / FPS)); keep = slice(None, None, step)
    kps = z['kps'][keep].astype(float); sc = z['scores'][keep].astype(float)
    xy, cf = kps[:, :17].copy(), sc[:, :17].copy()
    # 손발 끝을 손가락·발가락 점으로 (COCO-WholeBody: 17-18 왼 엄지·새끼발가락, 20-21 오른쪽, 91-111 왼손, 112-132 오른손)
    ends = {}
    if RTMW_ENDS in ('hand', 'both'): ends.update({9: range(91, 112), 10: range(112, 133)})
    if RTMW_ENDS in ('foot', 'both'): ends.update({15: [17, 18], 16: [20, 21]})
    for j, pts in ends.items():
        w = np.clip(sc[:, list(pts)], 0, None) + 1e-6           # 점수 가중 평균
        xy[:, j] = (kps[:, list(pts)] * w[..., None]).sum(1) / w.sum(1, keepdims=True); cf[:, j] = sc[:, list(pts)].mean(1)
    xy = xy / [int(z['width']), int(z['height'])]
    return fill(xy, cf), cf, z['frame'][keep], step


def features(xy, cf, flip=False):
    if flip:
        xy = xy[:, FLIP].copy(); xy[..., 0] = 1 - xy[..., 0]; cf = cf[:, FLIP]
    hip = xy[:, [11, 12]].mean(1, keepdims=True)
    sh = xy[:, [5, 6]].mean(1, keepdims=True)
    scale = np.median(np.linalg.norm((sh - hip)[:, 0], axis=-1)) + 1e-3        # 몸통 길이
    # 자세(절대 위치)는 넣지 않음: 영상 40개로는 외워버림. 영상이 바뀌어도 통하는 속도·이동량만.
    J = END + [KP.index(k) for k in ['l_elbow', 'r_elbow', 'l_knee', 'r_knee']]
    p = xy[:, J] / scale
    sm = lambda a: np.apply_along_axis(lambda c: np.convolve(c, np.ones(5) / 5, 'same'), 0, a)
    spd = sm(np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=-1))           # 관절 8개 속도
    hipm = hip[:, 0] / scale
    hips = sm(np.linalg.norm(np.diff(hipm, axis=0, prepend=hipm[:1]), axis=-1))[:, None]
    relspd = sm(np.linalg.norm(np.diff(p[:, :4] - hipm[:, None], axis=0, prepend=(p[:1, :4] - hipm[:1, None])), axis=-1))
    disp = []
    for w in (8, 16):                                                              # 앞뒤 w프레임 사이 이동량
        pp = np.pad(p[:, :4], ((w, w), (0, 0), (0, 0)), mode='edge')
        disp.append(np.linalg.norm(pp[2 * w:] - pp[:-2 * w], axis=-1))
    f = np.concatenate([np.log1p(spd * 20), np.log1p(relspd * 20), *disp, hips * 20, cf[:, END]], 1)
    return np.clip(f, -10, 10).astype(np.float32)


USE_AUTO = False   # True면 툴 자동 분할(auto_moves)을 입력으로 같이 줌 (--use-auto)


def auto_channels(auto, frames, flip=False):
    """자동 분할 → 프레임마다 [자동 경계, lh, rh, lf, rf]"""
    a = np.zeros((len(frames), 5), np.float32)
    if not auto: return a
    for s, e, lab in parse_auto(auto):
        i0, i1 = np.searchsorted(frames, [s, e])
        for k in lab.split('+'): a[i0:i1, 1 + LIMBS.index(k)] = 1
        for b in (i0, i1): a[max(0, b - 1):b + 2, 0] = 1
    if flip: a = a[:, [0, 2, 1, 4, 3]]
    return a


def feats(v, flip=False):
    f = features(v['xy'], v['cf'], flip)
    return np.concatenate([f, auto_channels(v['auto'], v['frames'], flip)], 1) if USE_AUTO else f


def targets(rows, frames, flip=False):
    """프레임마다 [경계, lh, rh, lf, rf] + 마스크(라벨 구간 안인지)"""
    T = len(frames)
    y = np.zeros((T, 5), np.float32); m = np.zeros(T, np.float32)
    for _, r in rows.iterrows():
        i0, i1 = np.searchsorted(frames, [r['from_frame'], r['to_frame']])
        lim = [r[k] for k in LIMBS]
        if flip: lim = [lim[1], lim[0], lim[3], lim[2]]
        y[i0:i1, 1:] = lim; m[i0:i1] = 1
    for b in set(rows['from_frame']) | set(rows['to_frame']):
        i = min(np.searchsorted(frames, b), T - 1)
        y[max(0, i - 1):i + 2, 0] = 1
    m = np.convolve(m, np.ones(5), 'same').clip(0, 1)   # 구간 끝 경계도 포함
    return y, m


def load_all(labels_csv, pose_dir, pose='yolo', rtmw_dir=None, only_rtmw=False):
    L = pd.read_csv(labels_csv)
    for k in LIMBS: L[k] = L[k].astype(str).str.upper().eq('TRUE').astype(float)
    ix = pd.read_csv(os.path.join(pose_dir, 'index.csv'), encoding='utf-8-sig').set_index('video_id')
    vids = []
    for v, g in L.groupby('video_id'):
        done = g[g.status == 'done']
        if done.empty or v not in ix.index: continue
        m = ix.loc[v]
        npz = os.path.join(rtmw_dir or '', os.path.splitext(m.file_name)[0] + '.npz')
        if not os.path.exists(npz): npz = os.path.join(rtmw_dir or '', v + '.npz')   # 전체 구간 추출본은 video_id 이름
        if (pose == 'rtmw' or only_rtmw) and not os.path.exists(npz): continue
        if pose == 'rtmw': xy, cf, frames, step = load_rtmw(npz)
        else: xy, cf, frames, step = load_video(os.path.join(pose_dir, m.csv), m.fps, m.width, m.height)
        auto = g.auto_moves.dropna()
        vids.append(dict(id=v, rows=done.sort_values('from_frame'), xy=xy, cf=cf, frames=frames, fps=m.fps,
                         auto=auto.iloc[0] if len(auto) else None))
    return vids


# ---------- 모델 ----------
class TCN(nn.Module):
    def __init__(self, nin, h=32, layers=5, p=0.3):
        super().__init__()
        self.inp = nn.Conv1d(nin, h, 1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv1d(h, h, 3, padding=2 ** i, dilation=2 ** i), nn.GELU(),
                                                  nn.Dropout(p), nn.Conv1d(h, h, 1)) for i in range(layers))
        self.out = nn.Conv1d(h, 5, 1)

    def forward(self, x):                      # x: B,T,F → B,T,5
        z = self.inp(x.transpose(1, 2))
        for b in self.blocks: z = z + b(z)
        return self.out(z).transpose(1, 2)


def batch(items, dev):
    T = max(len(i[0]) for i in items)
    X = np.zeros((len(items), T, items[0][0].shape[1]), np.float32); Y = np.zeros((len(items), T, 5), np.float32)
    M = np.zeros((len(items), T), np.float32)
    for n, (x, y, m) in enumerate(items): X[n, :len(x)], Y[n, :len(x)], M[n, :len(x)] = x, y, m
    return [torch.tensor(a, device=dev) for a in (X, Y, M)]


def train(vids, seed, dev, epochs=400):
    torch.manual_seed(seed); np.random.seed(seed)
    items = []
    for v in vids:
        for fl in (False, True):              # 좌우 뒤집기로 2배
            y, m = targets(v['rows'], v['frames'], fl)
            items.append((feats(v, fl), y, m))
    X, Y, M = batch(items, dev)
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    net = TCN(X.shape[-1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    pw = torch.tensor([8., 1, 1, 1, 1], device=dev)   # 경계 프레임이 드물어서 가중
    for _ in range(epochs):
        net.train(); opt.zero_grad()
        loss = (nn.functional.binary_cross_entropy_with_logits(net((X - mu) / sd), Y, pos_weight=pw, reduction='none')
                .mean(-1) * M).sum() / M.sum()
        loss.backward(); opt.step()
    net.eval()
    return lambda x: torch.sigmoid(net((torch.tensor(x, device=dev)[None] - mu) / sd))[0].detach().cpu().numpy()


# ---------- 디코딩·채점 ----------
def decode(p, frames, thr=0.5, gap=5):
    """경계 확률 봉우리 → 경계, 구간마다 평균 손발 확률 > 0.5 (없으면 최댓값 하나)"""
    b = p[:, 0]
    pk = [i for i in range(1, len(b) - 1) if b[i] >= thr and b[i] >= b[i - 1] and b[i] >= b[i + 1]]
    keep = []
    for i in sorted(pk, key=lambda i: -b[i]):
        if all(abs(i - j) >= gap for j in keep): keep.append(i)
    keep = sorted(keep)
    segs = []
    for a, c in zip(keep[:-1], keep[1:]):
        lim = p[a:c, 1:].mean(0)
        on = lim > 0.5
        if not on.any(): on[lim.argmax()] = True
        segs.append((frames[a], frames[c], '+'.join(k for k, o in zip(LIMBS, on) if o)))
    return segs


def parse_auto(s):
    name = {'왼손': 'lh', '오른손': 'rh', '왼발': 'lf', '오른발': 'rf'}
    out = []
    for t in s.split(';'):
        fr, lab = t.split(':')
        a, c = map(int, fr.split('-'))
        out.append((a, c, '+'.join(sorted((name[x] for x in lab.split('+')), key=LIMBS.index))))
    return out


def score(rows, segs, fps):
    """경계 매칭(±TOL_S) tp/fp/fn + 사람 구간 가운데 프레임에서 손발 조합 일치"""
    tol = round(TOL_S * fps)
    lo, hi = rows['from_frame'].min(), rows['to_frame'].max()
    hb = sorted(set(rows['from_frame']) | set(rows['to_frame']))
    pb = sorted({x for s in segs for x in s[:2] if lo - tol <= x <= hi + tol})
    used, tp = set(), 0
    for b in hb:
        c = [x for x in pb if abs(x - b) <= tol and x not in used]
        if c: used.add(min(c, key=lambda x: abs(x - b))); tp += 1
    ok = n = 0
    for _, r in rows.iterrows():
        truth = '+'.join(k for k in LIMBS if r[k])
        if not truth: continue
        mid = (r['from_frame'] + r['to_frame']) / 2
        s = [x for x in segs if x[0] <= mid < x[1]]
        n += 1; ok += bool(s) and s[0][2] == truth
    return np.array([tp, len(pb) - len(used), len(hb) - tp, ok, n])


def summary(t):
    tp, fp, fn, ok, n = t
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(P=round(P, 3), R=round(R, 3), F1=round(2 * P * R / max(P + R, 1e-9), 3), limb=round(ok / n, 3), n_moves=int(n))


def cv(vids, dev, seeds=(0,), n_train=None, folds=5):
    rng = np.random.RandomState(123)
    order = rng.permutation(len(vids))
    tot, base = np.zeros(5), np.zeros(5)
    for f in range(folds):
        te = [vids[i] for i in order[f::folds]]
        tr_all = [vids[i] for i in order if i not in order[f::folds]]
        for s in seeds:
            tr = tr_all if n_train is None else [tr_all[i] for i in np.random.RandomState(s).permutation(len(tr_all))[:n_train]]
            pred = train(tr, s, dev)
            for v in te:
                tot += score(v['rows'], decode(pred(feats(v)), v['frames']), v['fps'])
        for v in te:
            if v['auto']: base += score(v['rows'], parse_auto(v['auto']), v['fps'])
    return summary(tot), summary(base), sum(len(v['rows']) for v in vids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', default=os.path.join(HERE, 'data', 'labels_juha.csv'))
    ap.add_argument('--pose-dir', default=r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose')
    ap.add_argument('--pose', choices=['yolo', 'rtmw'], default='yolo')
    ap.add_argument('--rtmw-dir', default=r'C:/Users/SSAFY/Downloads/pose_rtmw_v1/pose_rtmw_v1')
    ap.add_argument('--only-rtmw', action='store_true', help='RTMW가 있는 영상만 (포즈 비교를 같은 영상으로)')
    ap.add_argument('--use-auto', action='store_true', help='툴 자동 분할을 입력으로 같이 줌')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--curve', action='store_true')
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    a = ap.parse_args()
    global USE_AUTO; USE_AUTO = a.use_auto
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    vids = load_all(a.labels, a.pose_dir, a.pose, a.rtmw_dir, a.only_rtmw)
    print(f'포즈={a.pose} 자동분할입력={a.use_auto} 영상 {len(vids)}개, 동작 {sum(len(v["rows"]) for v in vids)}개, device={dev}', flush=True)
    os.makedirs(a.out, exist_ok=True)
    model, base, _ = cv(vids, dev, seeds=tuple(range(a.seeds)))
    res = dict(model=model, auto_baseline=base)
    print('모델   ', model, '\n자동분할', base, flush=True)
    if a.curve:
        tr_n = len(vids) - -(-len(vids) // 5)      # fold당 학습 영상 수
        moves_per_vid = np.mean([len(v['rows']) for v in vids])
        curve = []
        for n in [4, 8, 16, 24, tr_n]:
            m, _, _ = cv(vids, dev, seeds=tuple(range(a.seeds)), n_train=n)
            curve.append(dict(train_videos=n, train_moves=round(n * moves_per_vid), **m))
            print(curve[-1], flush=True)
        res['curve'] = curve
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        plt.rcParams['font.family'] = 'Malgun Gothic'
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        x = [c['train_moves'] for c in curve]
        for i, (k, name) in enumerate([('F1', '경계 F1 (±0.2초)'), ('limb', '움직인 손발 일치')]):
            ax[i].plot(x, [c[k] for c in curve], 'o-', label='모델')
            ax[i].axhline(base[k], ls='--', c='gray', label='툴 자동 분할')
            ax[i].set_xscale('log'); ax[i].set_xlabel('학습 동작 수'); ax[i].set_title(name); ax[i].legend()
        fig.tight_layout(); fig.savefig(os.path.join(a.out, 'learning_curve.png'), dpi=120)
    json.dump(res, open(os.path.join(a.out, 'results.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
