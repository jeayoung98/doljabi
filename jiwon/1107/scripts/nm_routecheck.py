"""유사 루트 채점이 클릭 루트 채점과 같은 방향인지 확인: 팀 test 12개 영상에서 루트만 바꿔 같은 모델로 채점
사용: NM_DS=dataset_1106.pkl python scripts/nm_routecheck.py
"""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('NM_DS', 'dataset_1106.pkl')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_teameval as TE
from nm_teameval import OUT
import copy


def main():
    cx = TE.setup(); df, key = cx['df'], cx['key']
    excl, T = TE.team_test()
    pr = json.load(open(os.path.join(OUT, 'pseudoroute.json'), encoding='utf-8'))
    tr = np.array([i for i in df.index if df.video_id[i] not in excl and df.move_type[i] != 'prep'])
    te = np.array([i for i in df.index if key[i] in T])
    T2 = copy.deepcopy(T)
    for k, t in T2.items():
        r = pr[t['v']]; t['holds'] = np.array(r['holds'], float) * [r['W'], r['H']]
    out = {}
    for name, TT in (('클릭 루트', T), ('유사 루트', T2)):
        stat = {}
        res = TE.run_fold(cx, tr, te, TT, stat)
        print(f'--- {name}'); TE.print_stat(stat)
        out[name] = TE.report({k: v for k, v in res.items() if '자리 보장' not in k}, f'test 12영상 · {name}')
    json.dump(out, open(os.path.join(OUT, 'routecheck.json'), 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
