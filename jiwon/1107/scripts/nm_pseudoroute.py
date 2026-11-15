"""유사 루트: 영상마다 사람이 찍은 홀드 접촉점(검토된 a_pt·b_pt 중 접촉 H)을 모아 같은 홀드끼리 묶는다.

- 묶기: 완전 연결 군집, 거리 기준 = 영상별 팔길이 × CUT(0.15, test 12개 클릭 루트 대비 순도 98%·쪼개짐 1%)
- 카메라 이동 점검: 같은 손발이 홀드에 도착(b, 직접 찍음)한 뒤 다음에 그 손발이 움직일 때 출발점(a, 직접 찍음)이
  같은 자리여야 한다. 그 차이(팔길이 단위) 중앙값·p90 을 영상마다 잰다.
- 검증: 팀 test 12개 영상의 클릭 루트(holds_route.json)와 비교
사용: python scripts/nm_pseudoroute.py  → out/nextmove/pseudoroute.json
"""
import os, sys, json, csv
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'out', 'nextmove')
REF = os.path.join(ROOT, 'out', 'labelpose_ref')
CUT = float(os.environ.get('NM_CUT', '0.15'))


def arm_len(kps):
    Ls = [np.linalg.norm(k[s, :2] - k[e, :2]) + np.linalg.norm(k[e, :2] - k[w, :2]) for k in kps if k[:, 2].any()
          for s, e, w in ((5, 7, 9), (6, 8, 10)) if min(k[s, 2], k[e, 2], k[w, 2]) > 0.3]
    return float(np.percentile(Ls, 90)) if Ls else np.nan


def split(s):
    c = (s or '').split('|'); return (c + [''] * 4)[:4]


def xy(x):
    try: a, b = x.split(','); return float(a), float(b)
    except ValueError: return None


def load_rows():
    rows = json.load(open(os.path.join(ROOT, 'out', 'sheet_backup_1106_1554.json'), encoding='utf-8'))['rows']
    return [r for r in rows if r['status'] == 'done' and r['ct_ok'] == 'TRUE']


def video_info():
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    info = {}
    for v, r in idx.items():
        p = os.path.join(ROOT, 'out', 'skeleton', v + '.npz')
        if not os.path.exists(p): continue
        z = np.load(p); h, w = z['hw']; W, H = float(r['width']), float(r['height'])
        k = z['kp'].astype(float).copy(); k[..., 0] *= W / w; k[..., 1] *= H / h
        info[v] = dict(W=W, H=H, arm=arm_len(k))
    return info


def build(rows, info, cut=CUT):
    by = {}
    for r in rows: by.setdefault(r['video_id'], []).append(r)
    res = {}
    for v, rs in by.items():
        if v not in info or not np.isfinite(info[v]['arm']): continue
        W, H, arm = info[v]['W'], info[v]['H'], info[v]['arm']
        P = []
        for r in rs:
            for s in 'ab':
                ct = (r[s + '_ct'] + '????')[:4]
                for j, (p, mk) in enumerate(zip(split(r[s + '_pt']), split(r[s + '_ptmark']))):
                    q = xy(p)
                    if ct[j] == 'H' and q and mk != '.': P.append((q[0] * W, q[1] * H))
        P = np.unique(np.round(np.array(P), 1), axis=0)
        if len(P) == 0: continue
        lab = fcluster(linkage(P, 'complete'), cut * arm, 'distance') if len(P) > 1 else np.array([1])
        C = np.array([P[lab == c].mean(0) for c in np.unique(lab)])
        # 카메라 이동 점검: 같은 손발 b(도착, 직접) → 다음 움직일 때 a(출발, 직접)
        rs2 = sorted(rs, key=lambda r: (r['attempt_id'], int(float(r['from_frame']))))
        gap = []
        for att in {r['attempt_id'] for r in rs2}:
            seq = [r for r in rs2 if r['attempt_id'] == att]
            for j, l in enumerate(('lh', 'rh', 'lf', 'rf')):
                last = None
                for r in seq:
                    a_ct, b_ct = (r['a_ct'] + '????')[:4], (r['b_ct'] + '????')[:4]
                    if r[l] == 'TRUE':
                        pa, ma = xy(split(r['a_pt'])[j]), split(r['a_ptmark'])[j]
                        if last is not None and a_ct[j] == 'H' and pa and ma != '.':
                            gap.append(np.hypot(pa[0] * W - last[0], pa[1] * H - last[1]) / arm)
                        pb, mb = xy(split(r['b_pt'])[j]), split(r['b_ptmark'])[j]
                        last = (pb[0] * W, pb[1] * H) if (b_ct[j] == 'H' and pb and mb != '.') else None
        res[v] = dict(holds=(C / [W, H]).round(4).tolist(), n_pts=len(P), arm=arm, W=W, H=H,
                      gap_med=float(np.median(gap)) if gap else None, gap_p90=float(np.percentile(gap, 90)) if gap else None,
                      n_gap=len(gap), n_moves=len(rs))
    return res


def compare(res):
    route = json.load(open(os.path.join(REF, 'holds_route.json'), encoding='utf-8'))
    out = []
    for v, rt in route.items():
        if v not in res: continue
        W, H, arm = res[v]['W'], res[v]['H'], res[v]['arm']
        R = np.array([h[:2] for h in rt['holds']], float) * [W, H]
        C = np.array(res[v]['holds']) * [W, H]
        D = np.hypot(*(R[:, None] - C[None]).transpose(2, 0, 1)) / arm
        rec = (D.min(1) <= 0.3).mean()                  # 클릭 루트 홀드 중 유사 루트에 있는 비율
        prec = (D.min(0) <= 0.3).mean()                 # 유사 루트 홀드 중 클릭 루트에 있는 비율
        # 한 클릭 홀드에 유사 홀드가 여러 개 붙음(쪼개짐) / 유사 홀드 하나가 클릭 홀드 여럿에 가까움(합쳐짐)
        near = D <= 0.3
        split_ = (near.sum(1) > 1).mean(); merge = (near.sum(0) > 1).mean()
        out.append((v, len(R), len(C), rec, prec, split_, merge, res[v]['gap_med'], res[v]['gap_p90']))
    return out


if __name__ == '__main__':
    rows = load_rows(); info = video_info()
    for cut in (0.1, 0.15, 0.2, 0.3):
        res = build(rows, info, cut)
        cmp_ = compare(res)
        a = np.array([c[1:7] for c in cmp_], float)
        print(f'CUT {cut}: 영상 {len(res)} | test12 클릭 {a[:,0].mean():.1f}개 / 유사 {a[:,1].mean():.1f}개 | '
              f'클릭→유사 있음 {a[:,2].mean():.0%} | 유사→클릭 있음 {a[:,3].mean():.0%} | 쪼개짐 {a[:,4].mean():.0%} | 합쳐짐 {a[:,5].mean():.0%}')
    res = build(rows, info, CUT)
    print('\n영상별 (CUT', CUT, ')')
    for c in compare(res):
        print(f'{c[0]}  클릭 {c[1]:>3}  유사 {c[2]:>3}  클릭→유사 {c[3]:.0%}  유사→클릭 {c[4]:.0%}  쪼개짐 {c[5]:.0%}  합쳐짐 {c[6]:.0%}  '
              f'이어짐 차이 중앙 {c[7] if c[7] is None else round(c[7], 2)} p90 {c[8] if c[8] is None else round(c[8], 2)}')
    g = np.array([r['gap_med'] for r in res.values() if r['gap_med'] is not None])
    g9 = np.array([r['gap_p90'] for r in res.values() if r['gap_p90'] is not None])
    print(f'\n전체 {len(res)}영상 이어짐 차이(팔길이) 중앙값 분포: {np.percentile(g, [10, 50, 90]).round(3)} | p90 분포 {np.percentile(g9, [10, 50, 90]).round(3)}')
    bad = sorted([(r['gap_p90'], v, r['n_gap']) for v, r in res.items() if r['gap_p90'] is not None], reverse=True)[:15]
    print('이어짐 p90 큰 영상:', [(v, round(p, 2), n) for p, v, n in bad])
    json.dump(res, open(os.path.join(OUT, 'pseudoroute.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    print('saved pseudoroute.json')
