"""유사 루트로 전체 영상 교차검증 채점 (팀 기준과 같은 판정)

- 루트: nm_pseudoroute.py 가 만든 영상별 유사 루트(사람이 찍은 홀드 접촉점 묶음, pseudoroute.json)
  카메라가 움직인 영상(같은 손발 도착→다음 출발 위치 차이 p90 > 0.5팔길이)은 채점에서 뺌
- 채점 동작: 팀 build_table 과 같은 ok 조건(ct_ok, 포즈 손발 끝이 클릭에서 0.5팔길이 안). prep 은 따로 표시만
- 판정: nm_teameval 과 같음 (홀드 = 같은 루트 홀드, 벽·허공 = 0.3팔길이 안)
- 나누기: 영상 단위 5겹 (GroupKFold). 학습 = 그 겹의 시험 영상 뺀 나머지 전부(prep 제외)
- 주의: 유사 루트는 실제로 잡은 홀드만이라 클릭 루트(test 12개 평균 15.6개)보다 후보가 적다(평균 약 12개) → 문제가 조금 쉬움
사용: NM_DS=dataset_1106.pkl python scripts/nm_routeeval.py
"""
import os, sys, json, time, csv
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('NM_DS', 'dataset_1106.pkl')
import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_teameval as TE
from nm_teameval import L, OUT, ROOT, joints, arm_len, pts, END

DRIFT = 0.5
# 실험별 변형 (NM_EXP)
EXPS = {
    'base': (None, (False, True)),
    'held': ({'넓힘 (기준)': ('넓게', 10, 'base'),
              '넓힘 + 잡은 홀드 허용': ('넓게+잡은', 10, 'base'),
              '넓힘 + 순위 모델 다시 학습(범위·잡은 홀드 포함)': ('넓게', 10, 'all'),
              '넓힘 + 잡은 홀드 허용 + 순위 모델 다시 학습': ('넓게+잡은', 10, 'all')}, (False,)),
    'held2': ({'넓힘 + 순위 모델 다시 학습': ('넓게', 10, 'all'),
               '넓힘 + 순위 모델 다시 학습 + 잡은 홀드 고정 확률': ('넓게+잡은고정', 10, 'all')}, (False,)),
}
EXP = os.environ.get('NM_EXP', 'base')


def route_T():
    """유사 루트 기준 채점 동작 {(video, from_frame): 정보} (팀 ok 조건 그대로)"""
    route = json.load(open(os.path.join(OUT, 'pseudoroute.json'), encoding='utf-8'))
    rows = json.load(open(os.path.join(ROOT, 'out', 'sheet_backup_1106_1554.json'), encoding='utf-8'))['rows']
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    drift = sorted(v for v, r in route.items() if (r['gap_p90'] or 0) > DRIFT)
    by = {}
    for r in rows:
        if r['status'] == 'done': by.setdefault(r['video_id'], []).append(r)
    out = {}
    for v, rt in route.items():
        if v in drift: continue
        z = np.load(os.path.join(ROOT, 'out', 'skeleton', v + '.npz')); h, w = z['hw']
        W, H = float(idx[v]['width']), float(idx[v]['height'])
        kps = z['kp'].astype(float).copy(); kps[..., 0] *= W / w; kps[..., 1] *= H / h
        kp = dict(zip(z['frame'].tolist(), kps)); arm = arm_len(kps)
        hold = np.array(rt['holds'], float) * [W, H]
        for r in by.get(v, []):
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
    return drift, out


def main():
    t0 = time.time()
    cx = TE.setup(); df, key = cx['df'], cx['key']
    drift, T = route_T()
    te_all = np.array([i for i in df.index if key[i] in T and df.move_type[i] != 'prep'])
    vids = df.video_id.values[te_all]
    print(f'유사 루트 채점: {len(te_all)}동작 / {len(set(vids))}영상 (카메라 이동으로 뺀 영상 {drift}) '
          f'| 루트 홀드 평균 {np.mean([len(t["holds"]) for t in T.values()]):.1f}개', flush=True)
    var, quota = EXPS[EXP]
    res, stat = {}, {}
    for f, (_, ti) in enumerate(GroupKFold(5).split(te_all, groups=vids)):
        te = te_all[ti]; tv = set(vids[ti])
        tr = np.array([i for i in df.index if df.video_id[i] not in tv and df.move_type[i] != 'prep'])
        print(f'[겹 {f + 1}/5] 학습 {len(tr)}동작 / 시험 {len(te)}동작·{len(tv)}영상', flush=True)
        r = TE.run_fold(cx, tr, te, T, stat, var=var, quota=quota)
        for k, v in r.items(): res.setdefault(k, []).extend(v)
    print(f'채점 끝 ({time.time() - t0:.0f}s)'); TE.print_stat(stat)
    out = {'유사 루트 5겹': TE.report(res, '유사 루트 5겹')}
    json.dump({k: [(r[0], r[1], {str(kk): bool(vv) for kk, vv in r[2].items()}) for r in v] for k, v in res.items()},
              open(os.path.join(OUT, f'routeeval_{EXP}_raw.json'), 'w', encoding='utf8'), ensure_ascii=False)
    if EXP != 'base':                                   # 팀 공식 test 도 같이
        excl, T2 = TE.team_test()
        tr = np.array([i for i in df.index if df.video_id[i] not in excl and df.move_type[i] != 'prep'])
        te = np.array([i for i in df.index if key[i] in T2])
        stat2 = {}
        r = TE.run_fold(cx, tr, te, T2, stat2, var=var, quota=quota)
        print('\n--- 팀 공식 test (클릭 루트)'); TE.print_stat(stat2)
        out['팀 공식 test'] = TE.report(r, '팀 공식 test')
    name = f'routeeval_{EXP}.json'
    json.dump(out, open(os.path.join(OUT, name), 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=float)
    print('saved', name)


if __name__ == '__main__':
    main()
