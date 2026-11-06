"""다음 동작 예측 + 실제 홀드에 붙이기. next_move.py의 바깥(5-fold) 예측을 그대로 쓰고, 홀드가 있는 영상에서만 채점.

홀드 = 서버 holds.json (freeclimbs YOLO + MobileSAM 외곽선, 기준 화면 px). 카메라가 흔들린 영상은 서버 보정 행렬로 기준 화면에 맞춤.
정답 위치 = 주 손발의 B 끝점(사람이 찍은 점). "홀드 적중" = 후보 홀드 외곽선과 정답 점 거리 ≤ 0.1 몸통 (그 홀드를 골랐다).

후보 만드는 법 (모두 주 손발이 지금 잡고 있는 홀드는 뺌)
  손발3×홀드1 : 주 손발 확률 상위 3개, 각 손발의 예측 위치에서 가장 가까운 홀드 1개
  손발1×홀드3 : 1순위 손발 하나, 예측 위치에서 가까운 홀드 3개
  점수        : 모든 (손발, 홀드) 쌍을 log P(손발) − 거리²/(2σ²)로 점수 매겨 상위 3개 (σ = 0.5 몸통)

  python seg/next_move_holds.py [--cond label|video] [--method mlp|linear|rule]
"""
import argparse, json, os
import numpy as np, pandas as pd, cv2
import next_move as N

HERE = os.path.dirname(os.path.abspath(__file__))
SRV = os.path.join(HERE, 'data', 'server')
ON = 0.1   # 이 거리(몸통) 안이면 그 홀드 위로 봄


def load_holds(vid, n_frames):
    d = os.path.join(SRV, vid)
    if not os.path.exists(os.path.join(d, 'holds.json')): return None
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    if meta['n_frames'] != n_frames or meta.get('camera_motion') == 'excluded': return None
    hs = json.load(open(os.path.join(d, 'holds.json'), encoding='utf-8'))
    polys = [np.asarray(h['polygon_px'] or [[h['bbox_px'][0], h['bbox_px'][1]], [h['bbox_px'][2], h['bbox_px'][1]],
                                            [h['bbox_px'][2], h['bbox_px'][3]], [h['bbox_px'][0], h['bbox_px'][3]]], np.float32).reshape(-1, 1, 2) for h in hs]
    cam = pd.read_parquet(os.path.join(d, 'camera.parquet')).sort_values('frame_idx')
    Hs = cam[[f'h{i}' for i in range(9)]].ffill().bfill().to_numpy().reshape(-1, 3, 3)
    reg = meta.get('camera_motion') == 'registered'
    def to_ref(p, f):   # 그 프레임 화면 px → 기준 화면 px
        if not reg: return p
        H = Hs[min(int(np.searchsorted(cam.frame_idx.to_numpy(), f)), len(Hs) - 1)]
        q = np.c_[p, np.ones(len(p))] @ H.T; return q[:, :2] / q[:, 2:]
    return polys, to_ref


def gaps(p, polys):   # 점 하나 → 모든 홀드 외곽선까지 거리(px, 안이면 0)
    return np.array([max(0.0, -cv2.pointPolygonTest(c, (float(p[0]), float(p[1])), True)) for c in polys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', choices=['label', 'video'], default='label')
    ap.add_argument('--method', choices=['mlp', 'linear', 'rule'], default='mlp')
    ap.add_argument('--sigma', type=float, default=0.5)
    ap.add_argument('--out', default=os.path.join(HERE, 'out', 'next_move_holds'))
    a = ap.parse_args()
    rows = N.load(os.path.join(HERE, 'data', 'labels_all.csv'), os.path.join(HERE, 'data', 'rtmw_full'),
                  r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose')
    nf = pd.read_csv(r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose/index.csv').set_index('video_id').frames
    H = {v: load_holds(v, nf[v]) for v in {r['vid'] for r in rows}}
    vids = sorted({r['vid'] for r in rows}); order = np.random.RandomState(123).permutation(len(vids))
    seeds = (0,) if a.method == 'rule' else (0, 1, 2)
    out = []
    for fo in range(5):
        te_v = {vids[i] for i in order[fo::5]}
        tr = [r for r in rows if r['vid'] not in te_v]; te = [r for r in rows if r['vid'] in te_v and H[r['vid']]]
        if not te: continue
        for s in seeds:
            _, pm, pd_ = N.predict(tr, te, a.cond, a.method, s, True)
            for i, r in enumerate(te):
                polys, to_ref = H[r['vid']]; T = r['torso']; m = r['main']
                a0 = N.start_points(r, a.cond)                                     # 지금 손발 끝점 (video면 RTMW)
                A = to_ref(a0 * T, r['ff'])                                         # (기준 화면 px)
                P = to_ref((a0 + pd_[i]) * T, r['ff'])                             # 손발별 예측 위치
                B = to_ref((r['a'][m:m + 1] + r['disp'][m:m + 1]) * T, r['tf'])[0]  # 정답 위치
                gB = gaps(B, polys) / T; true_on = gB <= ON
                cur = [gaps(A[k], polys) / T <= ON for k in range(4)]               # 손발별 지금 잡은 홀드
                dP = [gaps(P[k], polys) / T for k in range(4)]
                top = np.argsort(-pm[i])
                def near(k, n):
                    d = np.where(cur[k], np.inf, dP[k]); return [(k, h) for h in np.argsort(d)[:n] if np.isfinite(d[h])]
                cands = {'손발3×홀드1': [c for k in top[:3] for c in near(k, 1)], '손발1×홀드3': near(top[0], 3)}
                sc = [(np.log(pm[i, k] + 1e-9) - dP[k][h] ** 2 / (2 * a.sigma ** 2), k, h) for k in range(4) for h in range(len(polys)) if not cur[k][h]]
                cands['점수'] = [(k, h) for _, k, h in sorted(sc, reverse=True)[:3]]
                hit = lambda c: any(k == m and true_on[h] for k, h in c)
                raw = [k == m and np.linalg.norm(pd_[i, k] - r['disp'][m]) < N.HIT for k in top[:3]]
                rec = dict(vid=r['vid'], seed=s, on_hold=true_on.any(), bct=r['bct'][m], raw1=raw[0], raw3=any(raw))
                for name, c in cands.items(): rec[name + '@1'] = hit(c[:1]); rec[name + '@3'] = hit(c)
                out.append(rec)
    o = pd.DataFrame(out)
    print(f'조건 {a.cond}, 모델 {a.method} | 채점 샘플 {len(o) // len(seeds)}개 (홀드 있는 영상 {o.vid.nunique()}개)')
    print(f'상한: 정답 점이 검출된 홀드 위(≤{ON} 몸통) {o.on_hold.mean():.1%}  | 사람 접촉 H인 것만 {o[o.bct == "H"].on_hold.mean():.1%}')
    res = {'n': int(len(o) // len(seeds)), 'upper': round(float(o.on_hold.mean()), 3), 'raw@1': round(float(o.raw1.mean()), 3), 'raw@3': round(float(o.raw3.mean()), 3)}
    print(f'홀드 없이 (0.3 몸통 반경)  @1 {o.raw1.mean():.1%}  @3 {o.raw3.mean():.1%}')
    for name in ['손발3×홀드1', '손발1×홀드3', '점수']:
        res[name] = {k: round(float(o[name + k].mean()), 3) for k in ['@1', '@3']}
        print(f'{name:8s} 홀드 적중 @1 {o[name + "@1"].mean():.1%}  @3 {o[name + "@3"].mean():.1%}')
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f'{a.cond}_{a.method}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
