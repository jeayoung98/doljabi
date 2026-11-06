"""경계는 툴 자동 분할(auto_moves) 그대로, 구간마다 "움직인 손발"만 모델이 다시 판별.

구간 × 손발 한 줄씩(손발 4개가 같은 모델을 나눠 씀): 그 손발의 이동량·경로·속도, 다른 손발 대비 비율,
손/발 여부, 자동 분할이 그 손발을 골랐는지 → 로지스틱 회귀(또는 작은 MLP).
정답 = 자동 구간 가운데 프레임을 덮는 사람 구간의 손발. 평가 = 영상 단위 5-fold, train_seg.score 그대로.

  python seg/limb_model.py            # CV: 자동 분할 / 이동량 규칙 / 모델
  python seg/limb_model.py --curve    # + 학습 영상 수별 곡선
"""
import argparse, json, os
import numpy as np, pandas as pd, torch, torch.nn as nn
import train_seg as S

HERE = os.path.dirname(os.path.abspath(__file__))


PAD_S = 0.0   # 구간 앞뒤로 넓혀서 볼 시간(초): 자동 경계가 조금 어긋나도 움직임을 잡도록


def seg_feats(v, s, e, auto_lab):
    """구간 하나 → (4, F) 손발별 특징"""
    fr = v['frames']; T = len(fr); pad = PAD_S * v['fps']
    i0, i1 = [min(int(np.searchsorted(fr, x)), T - 1) for x in (s - pad, e + pad)]
    xy = v['xy']
    hip = xy[:, [11, 12]].mean(1); sh = xy[:, [5, 6]].mean(1)
    scale = np.median(np.linalg.norm(sh - hip, axis=-1)) + 1e-3
    p = xy[:, S.END] / scale                                   # T,4,2 (몸통 길이 단위)
    a = np.median(p[max(0, i0 - 1):i0 + 2], 0); b = np.median(p[max(0, i1 - 1):i1 + 2], 0)
    disp = np.linalg.norm(b - a, axis=-1)
    step = np.linalg.norm(np.diff(p[i0:i1 + 1], axis=0), axis=-1) if i1 > i0 else np.zeros((1, 4))
    step = np.minimum(step, 0.5)                               # 뼈대 튐(한 프레임 0.5 몸통 이상) 잘라냄
    path = step.sum(0); fast = np.percentile(step, 90, axis=0); movefrac = (step > 0.03).mean(0)
    hipd = np.linalg.norm((hip[i1] - hip[i0]) / scale)
    cf = v['cf'][i0:i1 + 1, S.END].mean(0)
    on = np.array([k in auto_lab.split('+') for k in S.LIMBS], float)
    rel = lambda x: x / (x.max() + 1e-6)
    rank = lambda x: np.argsort(np.argsort(-x)) / 3
    f = np.stack([np.log1p(disp), np.log1p(path), fast, movefrac, rel(disp), rel(path), rank(disp), rank(path),
                  disp - hipd, cf, np.array([0, 0, 1, 1.]), on, np.full(4, np.log1p(i1 - i0))], 1)
    return f.astype(np.float32)


def human_segments(v):
    """사람 구간마다 (s, e, 그 자리 자동라벨, 특징, 정답) — 학습용(깨끗한 정답)"""
    A = S.parse_auto(v['auto']); out = []
    for _, r in v['rows'].iterrows():
        y = np.array([r[k] for k in S.LIMBS], np.float32)
        if not y.any(): continue
        mid = (r['from_frame'] + r['to_frame']) / 2
        lab = next((l for a, b, l in A if a <= mid < b), '')
        out.append((r['from_frame'], r['to_frame'], lab, seg_feats(v, r['from_frame'], r['to_frame'], lab), y))
    return out


SRV_DIR = None   # 서버 손발–홀드 접촉(fetch_server.py로 받은 것) 폴더. 주면 특징에 붙임
N_BASE = 13      # seg_feats 특징 수 → 접촉 특징은 그 뒤, 첫 칸이 '홀드 바뀜'
FILL_S = 0.0     # 접촉 빈칸(unknown)을 직전 홀드로 채울 최대 길이(초). 0 = 안 채움, 음수 = 무제한
FILL_BACK = False   # 직전 값이 없으면 바로 뒤 홀드로도 채움
CONTACTS = 'server'   # server = MediaPipe 판정(contacts.parquet), yolo = YOLO 판정(yolo_contacts.py), mix = 손 YOLO + 발 서버


def load_srv(v, n_frames):
    """접촉 파일 → 손발별 프레임 배열(잡은 홀드 문자열, 속도). 원본 프레임 수가 다르면(편집본) None"""
    d = os.path.join(SRV_DIR, v['id'])
    files = {'server': 'contacts.parquet', 'yolo': 'contacts_yolo.parquet'}
    need = {'server': ['server'], 'yolo': ['yolo'], 'mix': ['server', 'yolo']}[CONTACTS]
    if not all(os.path.exists(os.path.join(d, files[s])) for s in need): return None
    if json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))['n_frames'] != n_frames: return None
    src = {s: pd.read_parquet(os.path.join(d, files[s])) for s in need}
    out = {}
    for k in S.LIMBS:
        c = src['yolo' if CONTACTS == 'yolo' or (CONTACTS == 'mix' and k in ('lh', 'rh')) else 'server']
        x = c[c.limb == k.upper()].set_index('frame_idx').sort_index().reindex(range(n_frames))
        h = x.hold_id.fillna('unknown').astype(str)
        if FILL_S:   # 가려진(unknown) 동안은 직전에 잡던 홀드를 계속 잡고 있다고 봄 (none 뒤의 빈칸은 그대로)
            n = round(FILL_S * v['fps']) if FILL_S > 0 else None
            g = h.where(h != 'unknown')
            f = g.ffill(limit=n)
            if FILL_BACK: f = f.fillna(g.bfill(limit=n))   # 앞에 아무것도 없으면 바로 뒤 값으로
            h = f.where(g.notna() | f.astype(str).str.startswith('H'), 'unknown')   # 원래 값은 그대로, 채운 건 홀드만
        out[k] = (h.to_numpy(), x.speed_stature_s.fillna(0).to_numpy())
    return out


def srv_feats(v, s, e):
    """구간 하나 → (4, 10) 손발별 접촉 특징: 시작·끝 홀드가 바뀌었나, 구간 안에서 홀드를 뗀 비율, MediaPipe 속도"""
    s, e = int(s), int(e); fps = v['fps']; rows = []
    def hold(a):
        h = [x for x in a if x.startswith('H')]
        return max(set(h), key=h.count) if h else None
    for k in S.LIMBS:
        h, sp = v['srv'][k]; n = len(h)
        a, b = hold(list(h[max(0, s - 15):s + 3])), hold(list(h[max(0, e - 3):min(n, e + 15)]))
        seg = h[s:max(s + 1, e)]; spd = np.minimum(sp[s:max(s + 1, e)], 3)
        rows.append([float(a is not None and b is not None and a != b), float(a is not None and a == b),
                     float(a is not None), float(b is not None),
                     np.mean(seg == 'none'), np.mean(seg == 'unknown'), np.mean(np.char.startswith(seg.astype(str), 'H')),
                     np.log1p(len({x for x in seg if x.startswith('H')})), np.log1p(spd.sum() / fps), np.percentile(spd, 90)])
    return np.array(rows, np.float32)


def contact_rule(lab, f):
    """홀드가 바뀐 손발 = 움직임. 바뀐 손발이 없으면 자동 라벨 그대로"""
    on = f[:, N_BASE] > 0.5
    return '+'.join(k for k, o in zip(S.LIMBS, on) if o) if on.any() else lab


CTX = False   # 앞뒤 구간 맥락(자동 라벨·이동량)을 특징에 붙일지
PARTNER = [1, 0, 3, 2]   # 왼손↔오른손, 왼발↔오른발


def add_ctx(segs):
    """구간 순서대로 앞·뒤 구간 정보를 손발별로 붙임 (손발 기준 상대: 자기 / 짝 / 반대 종류)"""
    out = []
    for i, (s, e, lab, f, y) in enumerate(segs):
        cols = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(segs):
                on = np.array([k in segs[j][2].split('+') for k in S.LIMBS], float); d = segs[j][3][:, 0]
            else:
                on = np.zeros(4); d = np.zeros(4)
            other = np.array([on[2:].any(), on[2:].any(), on[:2].any(), on[:2].any()], float)
            cols += [on, on[PARTNER], other, d]
        cols += [np.full(4, float(i == 0)), np.full(4, float(i == len(segs) - 1))]
        out.append((s, e, lab, np.concatenate([f, np.stack(cols, 1).astype(np.float32)], 1), y))
    return out


def segments(v):
    """자동 구간마다 (s, e, 자동라벨, 특징, 정답 or None)"""
    out = []
    rows = v['rows']
    for s, e, lab in S.parse_auto(v['auto']):
        mid = (s + e) / 2
        h = rows[(rows['from_frame'] <= mid) & (rows['to_frame'] > mid)]
        y = np.array([h.iloc[0][k] for k in S.LIMBS], np.float32) if len(h) else None
        if y is not None and not y.any(): y = None
        f = seg_feats(v, s, e, lab)
        if SRV_DIR: f = np.concatenate([f, srv_feats(v, s, e)], 1)
        out.append((s, e, lab, f, y))
    return add_ctx(out) if CTX else out


def fit(segs, seed=0, hidden=0, epochs=600):
    torch.manual_seed(seed)
    X = np.concatenate([f for *_, f, y in segs if y is not None]); Y = np.concatenate([y for *_, y in segs if y is not None])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X, Y = torch.tensor((X - mu) / sd), torch.tensor(Y)
    net = nn.Linear(X.shape[1], 1) if not hidden else nn.Sequential(nn.Linear(X.shape[1], hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), 1e-2, weight_decay=1e-2)
    for _ in range(epochs):
        net.train(); opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(net(X)[:, 0], Y).backward(); opt.step()
    net.eval()
    return lambda f: torch.sigmoid(net(torch.tensor((f - mu) / sd))[:, 0]).detach().numpy()


def label(prob):
    on = prob > 0.5
    if not on.any(): on[prob.argmax()] = True
    return '+'.join(k for k, o in zip(S.LIMBS, on) if o)


def disp_rule(f):
    d = np.expm1(f[:, 0])
    return '+'.join(k for k, o in zip(S.LIMBS, d > 0.5 * d.max()) if o)


def cv(vids, seeds=(0,), n_train=None, hidden=0, folds=5, train_key='segs'):
    order = np.random.RandomState(123).permutation(len(vids))
    tot = {'model': np.zeros(5), 'auto': np.zeros(5), 'disp_rule': np.zeros(5)}
    if SRV_DIR: tot['contact_rule'] = np.zeros(5)
    for f in range(folds):
        te_i = set(order[f::folds]); te = [vids[i] for i in order[f::folds]]
        tr_all = [vids[i] for i in order if i not in te_i]
        for s in seeds:
            tr = tr_all if n_train is None else [tr_all[i] for i in np.random.RandomState(s).permutation(len(tr_all))[:n_train]]
            pred = fit([x for v in tr for x in v[train_key]], s, hidden)
            for v in te:
                tot['model'] += S.score(v['rows'], [(a, b, label(pred(ft))) for a, b, _, ft, _ in v['segs']], v['fps'])
        for v in te:
            tot['auto'] += S.score(v['rows'], [(a, b, l) for a, b, l, _, _ in v['segs']], v['fps'])
            tot['disp_rule'] += S.score(v['rows'], [(a, b, disp_rule(ft)) for a, b, _, ft, _ in v['segs']], v['fps'])
            if SRV_DIR: tot['contact_rule'] += S.score(v['rows'], [(a, b, contact_rule(l, ft)) for a, b, l, ft, _ in v['segs']], v['fps'])
    return {k: S.summary(t) for k, t in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', default=os.path.join(HERE, 'data', 'labels_juha.csv'))
    ap.add_argument('--pose-dir', default=r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose')
    ap.add_argument('--pose', choices=['yolo', 'rtmw'], default='yolo')
    ap.add_argument('--rtmw-ends', choices=['body', 'hand', 'foot', 'both'], default='body', help='RTMW 손발 끝: 손목·발목 / 손가락·발가락 중심')
    ap.add_argument('--rtmw-dir', default=os.path.join(HERE, 'data', 'rtmw_full'), help='RTMW 영상 전체 추출본 (seg/server/seg_rtmw.py)')
    ap.add_argument('--hidden', type=int, default=0, help='0 = 로지스틱 회귀, N = 은닉 N개 MLP')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--train-on', choices=['auto', 'human'], default='auto', help='학습할 구간: 자동 구간 or 사람 구간')
    ap.add_argument('--pad-s', type=float, default=0.0)
    ap.add_argument('--ctx', action='store_true', help='앞뒤 구간 맥락 특징 추가')
    ap.add_argument('--server', action='store_true', help='서버 손발–홀드 접촉 특징 추가 (seg/data/server, 있는 영상만)')
    ap.add_argument('--server-only', action='store_true', help='접촉 특징은 안 붙이고, 서버 결과가 있는 영상만으로 비교 (공정 비교용)')
    ap.add_argument('--fill-s', type=float, default=0.0, help='접촉 빈칸을 직전 홀드로 채울 최대 초 (음수 = 무제한)')
    ap.add_argument('--fill-back', action='store_true', help='직전 값이 없으면 뒤 홀드로도 채움')
    ap.add_argument('--contacts', choices=['server', 'yolo', 'mix'], default='server', help='접촉 판정 출처 (mix = 손 YOLO + 발 서버)')
    ap.add_argument('--curve', action='store_true')
    ap.add_argument('--out', default=os.path.join(HERE, 'out', 'limb'))
    a = ap.parse_args()
    global PAD_S, CTX, SRV_DIR, FILL_S, FILL_BACK, CONTACTS
    PAD_S = a.pad_s; CTX = a.ctx; FILL_S = a.fill_s; FILL_BACK = a.fill_back; CONTACTS = a.contacts
    if (a.ctx or a.server) and a.train_on == 'human': ap.error('--ctx/--server는 자동 구간 학습(--train-on auto)에서만')
    S.RTMW_ENDS = a.rtmw_ends
    vids = [v for v in S.load_all(a.labels, a.pose_dir, pose=a.pose, rtmw_dir=a.rtmw_dir) if v['auto']]
    if a.server or a.server_only:
        SRV_DIR = os.path.join(HERE, 'data', 'server')
        nf = pd.read_csv(os.path.join(a.pose_dir, 'index.csv')).set_index('video_id').frames
        for v in vids: v['srv'] = load_srv(v, nf[v['id']])
        vids = [v for v in vids if v['srv'] is not None]
        if a.server_only: SRV_DIR = None
    for v in vids: v['segs'] = segments(v); v['human'] = human_segments(v)
    key = 'segs' if a.train_on == 'auto' else 'human'
    n_moves = sum(len(v['rows']) for v in vids)
    print(f'영상 {len(vids)}개, 사람 동작 {n_moves}개, 자동 구간 {sum(len(v["segs"]) for v in vids)}개', flush=True)
    os.makedirs(a.out, exist_ok=True)
    res = cv(vids, tuple(range(a.seeds)), hidden=a.hidden, train_key=key)
    for k, r in res.items(): print(f'{k:10s}', r, flush=True)
    if a.curve:
        per = n_moves / len(vids); curve = []
        for n in [4, 8, 16, 24, len(vids) - -(-len(vids) // 5)]:
            r = cv(vids, tuple(range(a.seeds)), n_train=n, hidden=a.hidden, train_key=key)['model']
            curve.append(dict(train_videos=n, train_moves=round(n * per), **r)); print(curve[-1], flush=True)
        res['curve'] = curve
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        plt.rcParams['font.family'] = 'Malgun Gothic'
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot([c['train_moves'] for c in curve], [c['limb'] for c in curve], 'o-', label='모델 (자동 경계 + 손발 재판별)')
        ax.axhline(res['auto']['limb'], ls='--', c='gray', label='툴 자동 분할')
        ax.axhline(res['disp_rule']['limb'], ls=':', c='gray', label='이동량 규칙')
        ax.set_xscale('log'); ax.set_xlabel('학습 동작 수'); ax.set_title('움직인 손발 일치'); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, 'learning_curve.png'), dpi=120)
    json.dump(res, open(os.path.join(a.out, 'results.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
