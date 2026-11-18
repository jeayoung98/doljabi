"""팀 공식 채점 기준(labelpose, 11/06)으로 전체 자세 후보 생성기 채점

- test: 팀 고정 test_videos.txt 13개 중 카메라 움직인 v0623a9105b8 뺀 12개 영상, ok 동작 105개 (팀원 build_table 의 ok 를 그대로 재현)
- 학습: test 13개 영상을 뺀 나머지 (prep 제외). 11/06 시트 데이터셋(dataset_1106.pkl)
- 홀드 후보: 사람이 클릭한 그 문제 홀드만(holds_route.json). 벽 전체 검출 홀드는 안 씀
- 정답: 손발 조합이 같고, 움직인 손발마다
    홀드 도착 = 고른 홀드가 실제 도착 홀드와 같은 홀드 (실제 도착점을 가장 가까운 클릭 홀드에 배정, 0.3팔길이 이내)
    벽·허공 도착 = 접촉 종류가 같고 0.3팔길이 이내
  실제 도착점 = 클릭(있으면) 또는 포즈 손발 끝(손 중심 / 엄지발가락). 단위 = 영상별 팔길이(어깨-팔꿈치-손목 p90)
- hit@1·3·10, 종류별(한 손발→홀드/벽/허공, 여러 손발), 영상 단위 bootstrap 95% 구간
사용: NM_DS=dataset_1106.pkl python scripts/nm_teameval.py
"""
import os, sys, json, time, itertools
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('NM_DS', 'dataset_1106.pkl')
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_experiments as E
import nm_experiments2 as X
import nm_holdrank as R
from nm_fullpose import select, CTS

L, OUT, ROOT = E.L, E.OUT, os.path.dirname(E.OUT.rstrip('\\/').rsplit(os.sep, 1)[0])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, 'out', 'labelpose_ref')
KS = (1, 3, 10)
TOL = 0.3
END = [23, 24, 17, 20]
# 변형 = (홀드 후보 범위, 손발당 남길 홀드 수, 홀드 순위 모델)
#   후보 범위: 좁게 = 닿는 범위·지금 잡은 홀드 뺌 / 넓게 = 루트 전부·잡은 홀드 뺌 / 넓게+잡은 = 루트 전부
#   순위 모델: base = 검출 홀드·닿는 범위·잡은 홀드 뺀 후보로 학습 / all = 검출 홀드 전부(범위 제한·잡은 홀드 포함)로 학습
VAR = {'기존 (닿는 범위·손발당 홀드 2개)': ('좁게', 2, 'base'), '홀드 후보 넓힘 (문제 홀드 전부·10개)': ('넓게', 10, 'base')}
HELD = 0.15
GEO = [i for i in range(37) if not (7 <= i <= 14 or i == 20)]     # R.feat 중 박스 크기·검출 점수·출처·후보 수 빼고 위치 관계만


def joints(k):
    hand = [k[a:a + 21].mean(0) if k[a:a + 21, 2].mean() > 0.3 else k[w] for a, w in ((91, 9), (112, 10))]
    return np.r_[k[:23], hand]


def arm_len(kps):
    Ls = [np.linalg.norm(k[s, :2] - k[e, :2]) + np.linalg.norm(k[e, :2] - k[w, :2]) for k in kps if k[:, 2].any()
          for s, e, w in ((5, 7, 9), (6, 8, 10)) if min(k[s, 2], k[e, 2], k[w, 2]) > 0.3]
    return float(np.percentile(Ls, 90)) if Ls else np.nan


def pts(s):
    c = (s or '').split('|'); c += [''] * (4 - len(c)); o = []
    for x in c[:4]:
        try: a, b = x.split(','); o.append((float(a), float(b)))
        except ValueError: o.append((np.nan, np.nan))
    return np.array(o)


def team_test():
    """팀원 build_table 의 ok 동작 재현 → {(video, from_frame): 정보}"""
    tv = open(os.path.join(REF, 'test_videos.txt')).read().split()
    route = json.load(open(os.path.join(REF, 'holds_route.json'), encoding='utf-8'))
    rows = json.load(open(os.path.join(ROOT, 'out', 'sheet_backup_1106_1554.json'), encoding='utf-8'))['rows']
    import csv
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    out = {}
    for v in tv:
        if v not in route: continue                       # 카메라 움직인 영상은 문제 홀드 없음
        z = np.load(os.path.join(ROOT, 'out', 'skeleton', v + '.npz')); h, w = z['hw']
        W, H = float(idx[v]['width']), float(idx[v]['height'])
        kps = z['kp'].astype(float).copy(); kps[..., 0] *= W / w; kps[..., 1] *= H / h
        kp = dict(zip(z['frame'].tolist(), kps)); arm = arm_len(kps)
        hold = np.array([p[:2] for p in route[v]['holds']], float) * [W, H]
        for r in rows:
            if r['video_id'] != v or r['status'] != 'done': continue
            fa, fb = int(float(r['from_frame'])), int(float(r['to_frame']))
            ka, kb = kp.get(fa), kp.get(fb)
            if ka is None or kb is None or not (ka[:, 2].any() and kb[:, 2].any()): continue
            ja, jb = joints(ka), joints(kb)
            ca, cb = pts(r['a_pt']) * [W, H], pts(r['b_pt']) * [W, H]
            err = np.r_[np.linalg.norm(ca - ja[END, :2], axis=1), np.linalg.norm(cb - jb[END, :2], axis=1)] / arm
            if not (r['ct_ok'] == 'TRUE' and np.nanmax(err) < 0.5): continue
            ea = np.where(np.isnan(ca), ja[END, :2], ca); eb = np.where(np.isnan(cb), jb[END, :2], cb)
            out[(v, fa)] = dict(v=v, arm=arm, holds=hold, ea=ea, eb=eb, ct=(r['b_ct'] + '????')[:4],
                               mv=[r[l] == 'TRUE' for l in L], prep=r['move_type'] == 'prep')
    return set(tv), out


def true_hold(t, p):
    d = np.hypot(*(t['holds'] - p).T) / t['arm']
    return int(d.argmin()) if d.min() <= TOL else -1


def judge(cd, t):
    _, c, limbs = cd
    if sorted(c.split('+')) != sorted(l for l, m in zip(L, t['mv']) if m): return False
    for l, (ct, pos) in limbs.items():
        j = L.index(l)
        if ct != t['ct'][j]: return False
        if ct == 'H':
            if pos != t['th'][j] or pos < 0: return False
        elif np.hypot(*(pos - t['eb'][j])) / t['arm'] > TOL: return False
    return True


def cat(t):
    mv = [j for j in range(4) if t['mv'][j]]
    if len(mv) > 1: return '여러 손발'
    return {'H': '한 손발→홀드', 'W': '한 손발→벽', 'A': '한 손발→허공'}.get(t['ct'][mv[0]], '기타')


def setup():
    """데이터·모델 공통 준비 (한 번만)"""
    df = E.df
    MOV = df[[f'y_{l}' for l in L]].values.astype(bool); CT = df[[f'y_{l}_ct' for l in L]].values
    REFD = np.stack([df[[f'y_{l}_dx_ref', f'y_{l}_dy_ref']].values for l in L], 1)
    for l in L: df[f'y_{l}_dx'], df[f'y_{l}_dy'] = df[f'y_{l}_dx_ref'], df[f'y_{l}_dy_ref']
    E.D[:] = REFD
    df.loc[:, :] = X.recenter(df.copy())
    F4 = E.cols_of(E.FSETS['④ +직전동작']) + [f'o_{l}_{a}' for l in L for a in 'xy']
    key = list(zip(df.video_id, df.from_frame))
    _, hm, S, mean, reach = R.load()
    import csv
    src = sorted(f for f in os.listdir(OUT) if f.startswith('sheet_') and f.endswith('.csv'))[-1]
    rows = {(r['video_id'], int(float(r['from_frame']))): r for r in csv.DictReader(open(os.path.join(OUT, src), encoding='utf-8-sig')) if r['status'] == 'done'}
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    return dict(df=df, MOV=MOV, CT=CT, F4=F4, key=key, hm=hm, S=S, mean=mean, reach=reach, rows=rows, idx=idx)


def run_fold(cx, tr, te, T, stat, log=print, var=None, quota=(False, True)):
    """tr 로 학습, te(T 에 정답 있음) 채점 → {변형: [(영상, 종류, {k: 적중}, prep)]}"""
    var = var or VAR
    t0 = time.time()
    df, MOV, CT, F4, key = cx['df'], cx['MOV'], cx['CT'], cx['F4'], cx['key']
    hm, S, mean, reach, rows, idx = cx['hm'], cx['S'], cx['mean'], cx['reach'], cx['rows'], cx['idx']
    # 모델: 조합·접촉 트리, 위치 MDN — 학습 영상만
    Xtr, Xte = E.prep_X(df.iloc[tr], df.iloc[te], F4, fill=False)
    cnt = pd.Series(df.moved.values[tr]).value_counts(); keep = set(cnt[cnt >= 8].index)
    cm = HistGradientBoostingClassifier(**E.HGB).fit(Xtr, [c if c in keep else '기타' for c in df.moved.values[tr]])
    cp, ccls = cm.predict_proba(Xte), cm.classes_
    ctp = np.zeros((len(te), 4, 3))
    for j in range(4):
        m = MOV[tr, j] & np.isin(CT[tr, j], CTS)
        mc = HistGradientBoostingClassifier(**E.HGB).fit(Xtr[m], CT[tr, j][m]); pr = mc.predict_proba(Xte)
        for k, c in enumerate(mc.classes_): ctp[:, j, CTS.index(c)] = pr[:, k]
    pi, mu = X.m_nn(tr, te, cols=F4, kind='mdn', K=3, seed=0)['mix']
    log(f'  조합·접촉·MDN 학습 ({time.time() - t0:.0f}s)')

    # 홀드 순위: 학습 영상의 검출 홀드로 위치 관계 특징만 학습 → 루트 홀드에 적용
    trs = set(tr.tolist()); hmods = {}
    for mk in sorted({v[2] for v in var.values()}):
        Xh, yh = [], []
        for s in S:
            if s['i'] not in trs: continue
            D = R.boxes(hm, s['key'], 'YOLO + Mask R-CNN 홀드 + 다른 장면')
            for l, tg in s['tgt'].items():
                C = R.candidates(D, s, l, reach) if mk == 'base' else R.candidates(D, s, l, reach, keep_held=True, use_reach=False)
                if not len(C): continue
                y = R.hits(C, tg, s['T'])
                if y.any(): Xh.append(R.feat(C, s, l, mean)[:, GEO]); yh.append(y)
        hmods[mk] = HistGradientBoostingClassifier(**R.HGB).fit(np.concatenate(Xh), np.concatenate(yh))
        log(f'  홀드 순위 학습 [{mk}] {sum(map(len, yh))}후보 ({time.time() - t0:.0f}s)')
    need = {(v[0], v[2]) for v in var.values()}
    # 지금 잡은 홀드로 다시 가는 비율 (학습 동작, 사람 클릭 기준): 손발이 홀드→홀드로 움직일 때 도착점이 출발점 0.15몸통 안
    hp = []
    for i in tr:
        r = rows.get(key[i])
        if r is None: continue
        info = idx[df.video_id[i]]; W, H = float(info['width']), float(info['height'])
        a_, b_ = pts(r['a_pt']) * [W, H], pts(r['b_pt']) * [W, H]; ac, bc = (r['a_ct'] + '????')[:4], (r['b_ct'] + '????')[:4]
        for j, l in enumerate(L):
            if r[l] == 'TRUE' and ac[j] == 'H' and bc[j] == 'H' and np.isfinite(a_[j]).all() and np.isfinite(b_[j]).all():
                hp.append(np.hypot(*(b_[j] - a_[j])) / df.torso_px.values[i] <= HELD)
    held_prior = float(np.mean(hp)) if hp else 0.0
    log(f'  지금 잡은 홀드로 다시 가는 비율(학습) {held_prior:.1%}')

    res = {v + (' + 벽·허공 자리 보장' if q else ''): [] for v in var for q in quota}
    for q, i in enumerate(te):
        t = T[key[i]]; row = df.iloc[i]; Tpx = row.torso_px
        info = idx[t['v']]; W, H = float(info['width']), float(info['height'])
        ap = pts(rows[key[i]]['a_pt']) * [W, H]
        A = {l: (ap[j] if np.isfinite(ap[j]).all() else None) for j, l in enumerate(L)}
        s = dict(T=Tpx, A=A, row=row)
        t['th'] = [true_hold(t, t['eb'][j]) if t['ct'][j] == 'H' else -1 for j in range(4)]
        Hd = t['holds']; half = 0.1 * Tpx
        Dr = np.c_[Hd - half, Hd + half, np.ones(len(Hd)), np.zeros(len(Hd)), np.ones(len(Hd))]
        opts = {}
        for j, l in enumerate(L):
            mix = sorted([(pi[q, j, k], mu[q, j, k]) for k in range(pi.shape[2])], key=lambda z: -z[0])
            aend = t['ea'][j]
            holds = {hk: [] for hk, _ in need}
            if A[l] is not None:
                d = np.hypot(*(Hd - A[l]).T) / Tpx
                rng_ = {'좁게': np.where((d <= reach[l]) & (d > HELD))[0], '넓게': np.where(d > HELD)[0], '넓게+잡은': np.arange(len(d)),
                        '넓게+잡은고정': np.arange(len(d))}
                for hk, mk in need:
                    ix = rng_[hk]
                    if not len(ix): continue
                    p = hmods[mk].predict_proba(R.feat(Dr[ix], s, l, mean)[:, GEO])[:, 1]; p = p / max(p.sum(), 1e-9)
                    if hk == '넓게+잡은고정':                 # 잡은 홀드는 모델 점수 대신 학습 비율을 나눠 갖고, 나머지는 (1-비율)로 정규화
                        hd = d[ix] <= HELD
                        if hd.any() and (~hd).any():
                            p = np.where(hd, held_prior / hd.sum(), p * (1 - held_prior) / max(p[~hd].sum(), 1e-9))
                        elif hd.any(): p = np.full(len(ix), 1 / len(ix))
                    holds[(hk, mk)] = [(p[k], int(ix[k])) for k in np.argsort(-p)]
                    if t['mv'][j] and t['th'][j] >= 0:
                        stat.setdefault('hold_in_cands_' + hk, []).append(t['th'][j] in ix)
                        stat.setdefault(f'true_rank_{hk}_{mk}', []).append(([k for _, k in holds[(hk, mk)]] + [t['th'][j]]).index(t['th'][j]) if t['th'][j] in ix else 99)
                if t['mv'][j] and t['th'][j] >= 0: stat.setdefault('held_excluded', []).append(d[t['th'][j]] <= HELD)
            if t['mv'][j] and t['ct'][j] == 'H': stat.setdefault('true_on_hold', []).append(t['th'][j] >= 0)
            for v, (hk, nh, mk) in var.items():
                o = []
                for ci, ct in enumerate(CTS):
                    if ct == 'H':
                        pos = holds.get((hk, mk), [])[:nh]
                    else:
                        pos = [(w, aend + m * Tpx) for w, m in mix[:3 if ct == 'W' else 2]]
                    oc = sorted([(ctp[q, j, ci] * w, ct, xy) for w, xy in pos], key=lambda z: -z[0])
                    o += oc[:nh if ct == 'H' else 2]
                opts.setdefault(v, {})[l] = o
        top = sorted([(cp[q, k], c) for k, c in enumerate(ccls) if c != '기타'], key=lambda z: -z[0])[:6]
        for v in var:
            cands = []
            for pc, c in top:
                limbs = c.split('+')
                for combo in itertools.product(*[opts[v][l] for l in limbs]):
                    cands.append((pc * np.prod([o[0] for o in combo]), c, {l: (o[1], o[2]) for l, o in zip(limbs, combo)}))
            cands.sort(key=lambda z: -z[0])
            for qu in quota:
                hs = {k: any(judge(cd, t) for cd in (select(cands, k) if qu else cands[:k])) for k in KS}
                res[v + (' + 벽·허공 자리 보장' if qu else '')].append((t['v'], cat(t), hs, t['prep']))
    return res


def report(res, title, seed=0):
    """종류별 hit@k + 영상 단위 bootstrap 95% 구간 출력 → dict"""
    rng = np.random.default_rng(seed); out = {}
    for v, rs in res.items():
        print(f'\n== {v} ({title}, {len(rs)}동작 / {len({r[0] for r in rs})}영상) ==')
        print(f"{'종류':<12}{'줄 수':>6}" + ''.join(f'{"hit@" + str(k):>18}' for k in KS))
        vids = np.array([r[0] for r in rs]); out[v] = {}
        for c in ('전체', '한 손발→홀드', '한 손발→벽', '한 손발→허공', '여러 손발'):
            m = np.array([c == '전체' or r[1] == c for r in rs])
            if not m.any(): continue
            line = f'{c:<12}{m.sum():>6}'; out[v][c] = {'n': int(m.sum())}
            for k in KS:
                h = np.array([r[2][k] for r in rs], float)[m]; vv = vids[m]
                u = np.unique(vv); g = [np.where(vv == x)[0] for x in u]
                bs = [h[np.concatenate([g[j] for j in rng.integers(0, len(u), len(u))])].mean() for _ in range(1000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                line += f'   {h.mean():.2f} ({lo:.2f}-{hi:.2f})'; out[v][c][f'hit@{k}'] = [h.mean(), lo, hi]
            print(line)
    return out


def print_stat(stat):
    print(f'실제 홀드 도착점이 루트 홀드 0.3팔길이 안 {np.mean(stat["true_on_hold"]):.1%} | 지금 잡은 홀드(0.15몸통 안)로 다시 감 {np.mean(stat["held_excluded"]):.1%}')
    for k in sorted(stat):
        if k.startswith('hold_in_cands_'): print(f'  정답 홀드가 후보 안 [{k[14:]}] {np.mean(stat[k]):.1%}')
    for k in sorted(stat):
        if k.startswith('true_rank_'):
            r = np.array(stat[k]); print(f'  정답 홀드 순위 [{k[10:]}] 1위 {np.mean(r < 1):.1%} · 3위 안 {np.mean(r < 3):.1%} · 10위 안 {np.mean(r < 10):.1%}')
    sys.stdout.flush()


def main():
    t0 = time.time()
    cx = setup(); df, key = cx['df'], cx['key']
    excl, T = team_test()
    tr = np.array([i for i in df.index if df.video_id[i] not in excl and df.move_type[i] != 'prep'])
    te = np.array([i for i in df.index if key[i] in T])
    miss = [k for k in T if k not in set(key)]
    print(f'학습 {len(tr)}동작 / {df.video_id[tr].nunique()}영상 | test 팀 기준 {len(T)}동작 중 내 데이터에 있는 것 {len(te)} (없음 {len(miss)})', flush=True)
    stat = {}
    res = run_fold(cx, tr, te, T, stat)
    print(f'채점 끝 ({time.time() - t0:.0f}s)'); print_stat(stat)
    out = report(res, '팀 기준 test')
    json.dump(out, open(os.path.join(OUT, 'teameval.json'), 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=float)
    print('saved teameval.json')


if __name__ == '__main__':
    main()
