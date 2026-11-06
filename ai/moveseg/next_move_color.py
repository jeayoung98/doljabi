"""다음 동작 예측 + 홀드 붙이기 + 홀드 색. next_move_holds.py의 '점수' 후보에 색 항을 더한다.

문제 색 = 지금(A) 손이 잡고 있는 홀드들의 색 (손이 없으면 아무 손발이나). 후보 홀드와 문제 색의 거리 ΔE(Lab)가 작을수록 우대.
  점수 = log P(손발) − 거리²/(2σ²) − λ·ΔE/20        (부드럽게)
  또는 ΔE > T 인 홀드는 후보에서 뺌                 (거르기, 남는 게 없으면 거르지 않음)
바깥(5-fold) 예측은 한 번만 계산하고 여러 설정을 같은 예측으로 비교.

  python seg/next_move_color.py [--cond label|video]
"""
import argparse, json, os
import numpy as np, pandas as pd
import next_move as N, next_move_holds as NH

HERE = os.path.dirname(os.path.abspath(__file__))


def lab_dist(c1, c2):   # OpenCV Lab(0~255) → 밝기는 절반만 반영 (조명·그림자 차이)
    d = np.asarray(c1, float) - np.asarray(c2, float); d[..., 0] *= 0.5 * 100 / 255
    return np.sqrt((d ** 2).sum(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', choices=['label', 'video'], default='label')
    ap.add_argument('--sigma', type=float, default=0.5)
    ap.add_argument('--out', default=os.path.join(HERE, 'out', 'next_move_color'))
    a = ap.parse_args()
    rows = N.load(os.path.join(HERE, 'data', 'labels_all.csv'), os.path.join(HERE, 'data', 'rtmw_full'),
                  r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose')
    nf = pd.read_csv(r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose/index.csv').set_index('video_id').frames
    H, COL = {}, {}
    for v in {r['vid'] for r in rows}:
        H[v] = NH.load_holds(v, nf[v]); p = os.path.join(NH.SRV, v, 'hold_colors.json')
        COL[v] = np.array(json.load(open(p)), float) if H[v] and os.path.exists(p) else None
    vids = sorted({r['vid'] for r in rows}); order = np.random.RandomState(123).permutation(len(vids))
    V = {'점수 (색 없음)': ('soft', 0, 'all')}
    V.update({f'부드럽게 λ{l:g}': ('soft', l, 'all') for l in (0.5, 1, 2, 4)})
    V.update({f'거르기 ΔE≤{t}': ('hard', t, 'all') for t in (15, 25, 40)})
    V.update({f'거르기 ΔE≤{t} 손만': ('hard', t, 'hand') for t in (25,)})
    out, diag = [], []
    for fo in range(5):
        te_v = {vids[i] for i in order[fo::5]}
        tr = [r for r in rows if r['vid'] not in te_v]; te = [r for r in rows if r['vid'] in te_v and COL[r['vid']] is not None]
        if not te: continue
        for s in (0, 1, 2):
            _, pm, pd_ = N.predict(tr, te, a.cond, 'mlp', s, True)
            for i, r in enumerate(te):
                polys, to_ref = H[r['vid']]; col = COL[r['vid']]; T = r['torso']; m = r['main']
                a0 = N.start_points(r, a.cond)   # 지금 손발 끝점: label = 사람 점, video = RTMW 손목·발목
                A = to_ref(a0 * T, r['ff']); P = to_ref((a0 + pd_[i]) * T, r['ff'])
                B = to_ref((r['a'][m:m + 1] + r['disp'][m:m + 1]) * T, r['tf'])[0]
                true_on = NH.gaps(B, polys) / T <= NH.ON
                gA = [NH.gaps(A[k], polys) / T for k in range(4)]; cur = [g <= NH.ON for g in gA]
                held = [int(np.argmin(gA[k])) for k in (0, 1) if cur[k].any()] or [int(np.argmin(gA[k])) for k in (2, 3) if cur[k].any()]
                held = [h for h in held if not np.isnan(col[h]).any()]
                dE = np.min([lab_dist(col, col[h]) for h in held], 0) if held else np.zeros(len(polys))
                dE = np.nan_to_num(dE, nan=99.0)
                if s == 0 and held and true_on.any():   # 진단: 정답 홀드 색이 문제 색과 가까운가
                    diag.append(dict(true=float(dE[true_on].min()), others=float(np.median(dE))))
                dP = [NH.gaps(P[k], polys) / T for k in range(4)]
                rec = dict(vid=r['vid'], has_color=bool(held))
                for name, (kind, val, who) in V.items():
                    sc = []
                    for k in range(4):
                        use = who == 'all' or k < 2
                        for h in range(len(polys)):
                            if cur[k][h]: continue
                            x = np.log(pm[i, k] + 1e-9) - dP[k][h] ** 2 / (2 * a.sigma ** 2)
                            if kind == 'soft' and use: x -= val * dE[h] / 20
                            sc.append((x, k, h, kind == 'hard' and use and held and dE[h] > val))
                    keep = [c for c in sc if not c[3]] or sc
                    top = sorted(keep, key=lambda c: -c[0])[:3]
                    rec[name + '@1'] = top[0][1] == m and true_on[top[0][2]]
                    rec[name + '@3'] = any(k == m and true_on[h] for _, k, h, _ in top)
                out.append(rec)
    o = pd.DataFrame(out); dg = pd.DataFrame(diag)
    n = len(o) // 3
    print(f'조건 {a.cond} | 채점 샘플 {n}개, 영상 {o.vid.nunique()}개 | 문제 색을 알 수 있음(지금 잡은 홀드 있음) {o.has_color.mean():.1%}')
    print(f'진단: 정답 홀드와 문제 색 ΔE 중앙 {dg.true.median():.1f} vs 벽 전체 홀드 중앙 {dg.others.median():.1f} | 정답 홀드 ΔE≤25 {(dg.true <= 25).mean():.1%}')
    res = {}
    for name in V:
        res[name] = {k: round(float(o[name + k].mean()), 3) for k in ('@1', '@3')}
        print(f'{name:16s} 홀드 적중 @1 {res[name]["@1"]:.1%}  @3 {res[name]["@3"]:.1%}')
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(n=n, results=res), open(os.path.join(a.out, f'{a.cond}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
