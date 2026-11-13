"""다음 동작 추천(다자추) 학습 데이터 만들기: 시트 CSV(검수 완료 동작) + YOLO 포즈 → out/nextmove/dataset.pkl

한 줄 = 문제 하나: 장면 A(from_frame) 상태를 보고 → 움직일 팔다리(moved) · 도착 위치(b_pt) · 도착 접촉(b_ct)을 맞힘.
좌표는 골반(A 장면) 원점, 영상(사람)마다 한 번 잰 몸통 길이 = 1 단위. 카메라 이동은 안 움직인 팔다리의 이동량 중앙값으로 뺌.
사용: python scripts/nm_dataset.py [시트 csv]   (없으면 out/nextmove/sheet_*.csv 중 최신)
"""
import sys, glob, os, csv
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSE = os.path.join(ROOT, 'out', 'yolo_pose')
OUT = os.path.join(ROOT, 'out', 'nextmove')
LIMBS = ['lh', 'rh', 'lf', 'rf']
LIMB_KO = {'왼손': 'lh', '오른손': 'rh', '왼발': 'lf', '오른발': 'rf'}
JOINTS = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
          'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
LIMB_JOINT = {'lh': 'l_wrist', 'rh': 'r_wrist', 'lf': 'l_ankle', 'rf': 'r_ankle'}
LIMB_ROOT = {'lh': 'l_shoulder', 'rh': 'r_shoulder', 'lf': 'l_hip', 'rf': 'r_hip'}
CONF = 0.3
# 팀원 스켈레톤 (out/skeleton/<vid>.npz, COCO-WholeBody 133점, 키프레임만). POSE_SRC=yolo 면 예전처럼 YOLO만.
SKEL = os.path.join(ROOT, 'out', 'skeleton')
POSE_SRC = os.environ.get('POSE_SRC', 'skel')
SK_CONF = 1.0
LIMB_PTS = {'lh': list(range(91, 112)), 'rh': list(range(112, 133)),       # 손: 손 21점
            'lf': [15, 17, 18, 19], 'rf': [16, 20, 21, 22]}                  # 발: 발목 + 엄지발가락·새끼발가락·뒤꿈치
LIMB_DIR = {'lh': (91, 103), 'rh': (112, 124), 'lf': (19, 17), 'rf': (22, 20)}  # 손목→가운데 손가락 끝, 뒤꿈치→엄지발가락


def load_skel(vid, W=None, H=None):
    fn = os.path.join(SKEL, vid + '.npz')
    if POSE_SRC != 'skel' or not os.path.exists(fn): return None
    z = np.load(fn, allow_pickle=False)
    kp = z['kp'].astype(float); kp[kp[..., 2] < SK_CONF, :2] = np.nan
    if W is not None:                                   # 팀원 스켈레톤을 낮춘 해상도로 뽑은 영상(4K 등)은 원본 픽셀로 맞춤
        h, w = z['hw']; kp[..., 0] *= W / w; kp[..., 1] *= H / h
    return {int(f): kp[k, :, :2] for k, f in enumerate(z['frame'])}


def skel_limb(K, l):
    """손·발 점들의 중심 (사람이 찍는 '손발 끝점'에 가장 가까움)"""
    p = K[LIMB_PTS[l]]; p = p[np.isfinite(p).all(1)]
    return p.mean(0) if len(p) else None


def parse_pts(s):
    """'x,y|occ||x,y' → 4개 [x,y] 또는 None"""
    cells = (s or '').split('|')
    cells += [''] * (4 - len(cells))
    out = []
    for c in cells[:4]:
        try:
            x, y = c.split(',')
            out.append((float(x), float(y)))
        except ValueError:
            out.append(None)
    return out


def load_pose(vid):
    fn = os.path.join(POSE, vid + '.csv')
    if not os.path.exists(fn): return None
    df = pd.read_csv(fn)
    P = np.full((int(df.frame.max()) + 1, 17, 2), np.nan)
    f = df.frame.values.astype(int)
    for j, n in enumerate(JOINTS):
        ok = df[n + '_conf'].values >= CONF
        P[f[ok], j, 0] = df[n + '_x'].values[ok]
        P[f[ok], j, 1] = df[n + '_y'].values[ok]
    return P


def pose_at(P, f, win=2):
    """f 주변 ±win 프레임 중앙값 (픽셀)"""
    a, b = max(0, f - win), min(len(P), f + win + 1)
    if a >= b: return np.full((17, 2), np.nan)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return np.nanmedian(P[a:b], axis=0)


def body_scale(P):
    """영상마다 한 번: 신뢰도 높은 프레임들 길이의 상위 10% 값 (원근 단축 영향 최소).
    YOLO가 엉뚱한 점을 잡은 프레임(중앙값의 2배 넘는 길이)은 빼고 잼"""
    J = {n: P[:, i] for i, n in enumerate(JOINTS)}
    mid = lambda a, b: (J[a] + J[b]) / 2

    def seg(a, b):
        v = np.linalg.norm(J[a] - J[b], axis=1) if isinstance(a, str) else np.linalg.norm(a - b, axis=1)
        v = v[np.isfinite(v)]
        if len(v) < 10: return np.nan
        v = v[v < 2 * np.median(v)]
        return np.percentile(v, 90)

    torso = seg(mid('l_shoulder', 'r_shoulder'), mid('l_hip', 'r_hip'))
    side = lambda a, b, c: seg(a, b) + seg(b, c)
    arm = np.nanmean([side('l_shoulder', 'l_elbow', 'l_wrist'), side('r_shoulder', 'r_elbow', 'r_wrist')])
    leg = np.nanmean([side('l_hip', 'l_knee', 'l_ankle'), side('r_hip', 'r_knee', 'r_ankle')])
    return dict(torso=torso, arm=arm, leg=leg, shoulder=seg('l_shoulder', 'r_shoulder'))


def _ct(s, l):
    s = s or ''
    return s[LIMBS.index(l)] if len(s) == 4 else '?'


def context_feats(rec, r, prev_rows, prev_recs, P, fa, JA, A, T, fps):
    """A 장면 한 장 밖의 맥락 (전부 A 이전 정보만, 라벨링 추가 없음). 접두어 c_
    ① 움직임: 직전 동작 걸린 시간·쉰 시간, A 직전 0.33초·1초 골반/손발 이동(YOLO 전체 프레임, 손발 평균 기준이라 카메라 이동 상쇄),
       직전 동작의 골반 이동
    ② 무게중심: 어깨·골반 4점 평균 vs 지지점(홀드·벽에 닿은 손발, 사람 점)
    ③ 접촉 이력: 직전 2동작 시작 때 접촉(W·A), 이번 시도에서 지금까지 W·A 쓴 횟수, 직전 동작 손발 이동"""
    nan2 = (np.nan, np.nan)
    # ① 움직임
    if prev_rows:
        pr = prev_rows[-1]; pa, pb = int(float(pr['from_frame'])), int(float(pr['to_frame']))
        rec['c_prev_dur'], rec['c_gap'] = (pb - pa) / fps, (fa - pb) / fps
        same = prev_recs and prev_recs[-1]['from_frame'] == pa
        rec['c_ppel_x'], rec['c_ppel_y'] = (prev_recs[-1]['y_pel_dx'], prev_recs[-1]['y_pel_dy']) if same else nan2
    else:
        rec['c_prev_dur'] = rec['c_gap'] = rec['c_ppel_x'] = rec['c_ppel_y'] = np.nan
    ends = [JOINTS.index(LIMB_JOINT[l]) for l in LIMBS]

    def rel(f):
        J = pose_at(P, f, win=1)
        c = np.nanmean(J[ends], 0) if np.isfinite(J[ends]).any() else np.full(2, np.nan)
        return J, c
    J0, c0 = rel(fa)
    for tag, n in (('s', int(round(fps / 3))), ('l', int(round(fps)))):
        J1, c1 = rel(max(0, fa - n))
        pel0, pel1 = (J0[11] + J0[12]) / 2, (J1[11] + J1[12]) / 2
        v = ((pel0 - c0) - (pel1 - c1)) / T
        rec[f'c_pv{tag}_x'], rec[f'c_pv{tag}_y'] = v
        if tag == 's':                      # 손발 각각 0.33초 이동 (이미 떼기 시작했나)
            for l, j in zip(LIMBS, ends):
                rec[f'c_lv_{l}_x'], rec[f'c_lv_{l}_y'] = ((J0[j] - c0) - (J1[j] - c1)) / T
    # ② 무게중심 (A 장면 골반 원점 단위)
    pel = (JA[11] + JA[12]) / 2
    com = (np.nanmean(JA[[5, 6, 11, 12]], 0) - pel) / T
    sup = {l: (A[l] - pel) / T for l in LIMBS if A[l] is not None and rec[f'a_{l}_ctH'] + rec[f'a_{l}_ctW'] > 0}
    rec['c_nsup'] = len(sup); rec['c_nfoot'] = sum(l in sup for l in ('lf', 'rf'))
    if sup and np.isfinite(com).all():
        xs = np.array([p[0] for p in sup.values()])
        rec['c_com_s_x'] = com[0] - xs.mean()
        rec['c_com_out'] = max(xs.min() - com[0], com[0] - xs.max())     # +: 지지 폭 밖, -: 안쪽 (가장자리까지 거리)
        ft = [sup[l] for l in ('lf', 'rf') if l in sup]; hd = [sup[l] for l in ('lh', 'rh') if l in sup]
        rec['c_com_f_x'] = com[0] - np.mean([p[0] for p in ft]) if ft else np.nan
        rec['c_com_fy'] = np.mean([p[1] for p in ft]) - com[1] if ft else np.nan      # 발이 무게중심보다 얼마나 아래
        rec['c_com_hy'] = com[1] - np.mean([p[1] for p in hd]) if hd else np.nan      # 손에 얼마나 매달려 있나
    else:
        rec['c_com_s_x'] = rec['c_com_out'] = rec['c_com_f_x'] = rec['c_com_fy'] = rec['c_com_hy'] = np.nan
    # ③ 접촉 이력
    for h in (1, 2):
        pr = prev_rows[-h] if len(prev_rows) >= h else None
        for l in LIMBS:
            c = _ct(pr.get('a_ct'), l) if pr else '?'
            rec[f'c_h{h}_{l}_W'], rec[f'c_h{h}_{l}_A'] = int(c == 'W'), int(c == 'A')
    nW = nA = 0
    for pr in prev_rows:
        mv = {LIMB_KO[m] for m in (pr.get('moved') or '').split('+') if m in LIMB_KO}
        for l in mv:
            c = _ct(pr.get('b_ct'), l); nW += c == 'W'; nA += c == 'A'
    rec['c_nW'], rec['c_nA'] = nW, nA
    if prev_recs and prev_rows and prev_recs[-1]['from_frame'] == int(float(prev_rows[-1]['from_frame'])):
        d = np.array([[prev_recs[-1][f'y_{l}_dx'], prev_recs[-1][f'y_{l}_dy']] for l in LIMBS if prev_recs[-1][f'y_{l}']], float)
        d = d[np.isfinite(d).all(1)] if len(d) else d
        rec['c_pd_x'], rec['c_pd_y'] = d.mean(0) if len(d) else nan2
    else:
        rec['c_pd_x'] = rec['c_pd_y'] = np.nan


CTX_GROUPS = {
    'mot': ['c_prev_dur', 'c_gap', 'c_ppel_x', 'c_ppel_y', 'c_pvs_x', 'c_pvs_y', 'c_pvl_x', 'c_pvl_y']
           + [f'c_lv_{l}_{a}' for l in LIMBS for a in 'xy'],
    'com': ['c_nsup', 'c_nfoot', 'c_com_s_x', 'c_com_out', 'c_com_f_x', 'c_com_fy', 'c_com_hy'],
    'hist': [f'c_h{h}_{l}_{c}' for h in (1, 2) for l in LIMBS for c in 'WA'] + ['c_nW', 'c_nA', 'c_pd_x', 'c_pd_y'],
}


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(OUT, 'sheet_*.csv')))[-1]
    rows = list(csv.DictReader(open(src, encoding='utf-8-sig')))
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(POSE, 'index.csv'), encoding='utf-8-sig'))}
    # 검토 끝난 것만: 완료(done) + 접촉 검사 통과(ct_ok), 손만 고쳐 잡은 prep 제외
    keep_prep = bool(os.environ.get('NM_KEEP_PREP'))   # 팀 test 채점용: prep(손만 고쳐 잡기)도 남기고 move_type 으로 구분
    done = [r for r in rows if r['status'] == 'done' and r.get('moved') and (keep_prep or r.get('move_type', 'move') != 'prep')
            and r.get('ct_ok', 'TRUE') != 'FALSE']
    print('source', src, '| done moves', len(done), 'videos', len({r['video_id'] for r in done}))

    # 직전 동작용: 같은 영상·같은 시도 안에서 순서대로
    by_att = {}
    for r in sorted(done, key=lambda r: (r['video_id'], r.get('attempt_id', ''), int(float(r['from_frame'])))):
        by_att.setdefault((r['video_id'], r.get('attempt_id', '')), []).append(r)

    recs, skip, chk = [], {}, []
    for (vid, att), seq in by_att.items():
        info = idx.get(vid)
        P = load_pose(vid) if info else None
        if P is None: skip['no_pose'] = skip.get('no_pose', 0) + len(seq); continue
        W, H = float(info['width']), float(info['height'])
        S = body_scale(P)
        if not np.isfinite(S['torso']): skip['no_scale'] = skip.get('no_scale', 0) + len(seq); continue
        T = S['torso']                       # 몸 크기는 YOLO 전체 프레임으로 (키프레임만 있는 스켈레톤보다 안정적, 기존 결과와 단위 같음)
        SK = load_skel(vid, W, H)
        fps = float(info.get('fps') or 30) or 30.0
        prev, prev_recs = [], []
        for k, r in enumerate(seq):
            fa, fb = int(float(r['from_frame'])), int(float(r['to_frame']))
            moved = {LIMB_KO[m] for m in r['moved'].split('+') if m in LIMB_KO}
            if not moved: skip['bad_moved'] = skip.get('bad_moved', 0) + 1; continue
            JA, JB = pose_at(P, fa), pose_at(P, fb)
            KA = KB = None
            if SK is not None and fa in SK and fb in SK:      # 스켈레톤 몸 17점은 COCO 순서라 YOLO 와 같은 자리
                KA, KB = SK[fa], SK[fb]
                JA = np.where(np.isfinite(KA[:17]), KA[:17], JA); JB = np.where(np.isfinite(KB[:17]), KB[:17], JB)
            pel = (JA[11] + JA[12]) / 2
            if not np.isfinite(pel).all(): skip['no_pelvis'] = skip.get('no_pelvis', 0) + 1; continue
            ap, bp = parse_pts(r.get('a_pt')), parse_pts(r.get('b_pt'))
            px = lambda p: None if p is None else np.array([p[0] * W, p[1] * H])
            A = {l: px(ap[i]) for i, l in enumerate(LIMBS)}
            B = {l: px(bp[i]) for i, l in enumerate(LIMBS)}
            # 사람이 검토한 점만 씀: 비어 있으면(허공·가림) 빈 칸 그대로 (YOLO로 안 채움)
            srcA = {l: 'human' if A[l] is not None else 'none' for l in LIMBS}
            srcB = {l: 'human' if B[l] is not None else 'none' for l in LIMBS}
            for l in LIMBS:
                j = JOINTS.index(LIMB_JOINT[l])
                if A[l] is not None and np.isfinite(JA[j]).all(): chk.append(np.linalg.norm(A[l] - JA[j]) / T)
            # 카메라 이동 = 안 움직인 팔다리 이동량 중앙값
            still = [B[l] - A[l] for l in LIMBS if l not in moved and A[l] is not None and B[l] is not None]
            cam = np.median(still, axis=0) if still else np.zeros(2)
            rec = dict(video_id=vid, file_name=r['file_name'], attempt_id=r.get('attempt_id', ''), move_no=r['move_no'],
                       from_frame=fa, to_frame=fb, worker=r['worker'], moved='+'.join(l for l in LIMBS if l in moved),
                       n_still=len(still), torso_px=T, move_type=r.get('move_type', 'move'))
            for l in LIMBS:
                a = (A[l] - pel) / T if A[l] is not None else (np.nan, np.nan)
                rec[f'a_{l}_x'], rec[f'a_{l}_y'] = a
                rec[f'a_{l}_miss'] = int(A[l] is None)
                rec[f'a_{l}_yolo'] = int(srcA[l] == 'yolo')
                ct = (r.get('a_ct') or '????')[LIMBS.index(l)] if len(r.get('a_ct') or '') == 4 else '?'
                for c in 'HWA': rec[f'a_{l}_ct{c}'] = int(ct == c)
                # 정답
                rec[f'y_{l}'] = int(l in moved)
                if l in moved and A[l] is not None and B[l] is not None:
                    dxy = (B[l] - A[l] - cam) / T
                    rec[f'y_{l}_dx'], rec[f'y_{l}_dy'] = dxy
                else:
                    rec[f'y_{l}_dx'] = rec[f'y_{l}_dy'] = np.nan
                bct = (r.get('b_ct') or '')[LIMBS.index(l)] if len(r.get('b_ct') or '') == 4 else '?'
                rec[f'y_{l}_ct'] = bct if bct in 'HWA' else '?'
                rec[f'y_{l}_bsrc'] = srcB[l]
                # 참고용 정답(검토 안 됨): 사람 점이 없으면(허공·가림) YOLO 손목/발목으로. ref_src 로 구분
                j = JOINTS.index(LIMB_JOINT[l])
                pa = skel_limb(KA, l) if KA is not None else (JA[j] if np.isfinite(JA[j]).all() else None)
                pb = skel_limb(KB, l) if KB is not None else (JB[j] if np.isfinite(JB[j]).all() else None)
                a2 = A[l] if A[l] is not None else pa
                b2 = B[l] if B[l] is not None else pb
                if l in moved and a2 is not None and b2 is not None:
                    rec[f'y_{l}_dx_ref'], rec[f'y_{l}_dy_ref'] = (b2 - a2 - cam) / T
                    rec[f'y_{l}_ref_src'] = 'human' if (A[l] is not None and B[l] is not None) else 'yolo'
                else:
                    rec[f'y_{l}_dx_ref'] = rec[f'y_{l}_dy_ref'] = np.nan
                    rec[f'y_{l}_ref_src'] = 'none'
            for j, n in enumerate(JOINTS):
                v = (JA[j] - pel) / T
                rec[f'j_{n}_x'], rec[f'j_{n}_y'] = v
                # B 장면 전신 (YOLO, 검토 안 됨): A 골반 기준, 카메라 이동 보정 — 골반 예측·3D 판정 기준용
                v = (JB[j] - cam - pel) / T
                rec[f'bj_{n}_x'], rec[f'bj_{n}_y'] = v
            pelB = (JB[11] + JB[12]) / 2
            rec['y_pel_dx'], rec['y_pel_dy'] = (pelB - cam - pel) / T
            # 손발 방향 (스켈레톤만): 손목→가운데 손가락 끝, 뒤꿈치→엄지발가락 — 홀드를 쥐는지·발을 벽에 대는지 단서
            for l in LIMBS:
                a_, b_ = LIMB_DIR[l]
                v = (KA[b_] - KA[a_]) / T if KA is not None else np.full(2, np.nan)
                rec[f'o_{l}_x'], rec[f'o_{l}_y'] = v
            # 체형 비율 + 리치 사용률(지금 손발이 어깨/골반에서 팔·다리 길이의 몇 배 떨어져 있나)
            rec['b_arm'], rec['b_leg'], rec['b_shoulder'] = S['arm'] / T, S['leg'] / T, S['shoulder'] / T
            for l in LIMBS:
                root = JA[JOINTS.index(LIMB_ROOT[l])]
                L = S['arm'] if l in ('lh', 'rh') else S['leg']
                rec[f'r_{l}'] = np.linalg.norm(A[l] - root) / L if A[l] is not None and np.isfinite(root).all() else np.nan
            # 직전 동작 2개
            for h in (1, 2):
                pm = prev[-h] if len(prev) >= h else None
                for l in LIMBS: rec[f'p{h}_{l}'] = int(pm is not None and l in pm)
                rec[f'p{h}_none'] = int(pm is None)
            rec['k_in_attempt'] = k
            context_feats(rec, r, seq[:k], prev_recs, P, fa, JA, A, T, fps)
            prev.append(moved); prev_recs.append(rec)
            recs.append(rec)

    df = pd.DataFrame(recs)
    os.makedirs(OUT, exist_ok=True)
    name = os.environ.get('NM_DS', 'dataset.pkl')
    df.to_pickle(os.path.join(OUT, name))
    df.to_csv(os.path.join(OUT, name.replace('.pkl', '.csv')), index=False, encoding='utf-8-sig')
    print('samples', len(df), 'videos', df.video_id.nunique(), '| skipped', skip)
    print('moved', df.moved.value_counts().head(8).to_dict())
    tgt = sum(df[f'y_{l}_dx'].notna().sum() for l in LIMBS)
    print('moved-limb targets with point', tgt, '/', sum(df[f'y_{l}'].sum() for l in LIMBS))
    if chk: print('사람 점 vs YOLO 손목/발목 거리(몸통 단위) 중앙값 %.2f, 90%% %.2f' % (np.median(chk), np.percentile(chk, 90)))
    print('몸 비율 중앙값 arm %.2f leg %.2f shoulder %.2f' % (df.b_arm.median(), df.b_leg.median(), df.b_shoulder.median()))


if __name__ == '__main__':
    main()
