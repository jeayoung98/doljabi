"""홀드 위치만 알면 '어디로' 후보3 적중이 얼마나 오를 수 있나 (학습 없이 상한·기준선만 잼)

A 장면 프레임에서 공개 홀드 검출(FreeClimbs YOLOv8n, 단일 클래스)을 돌리고,
실제 움직인 팔다리의 도착점(사람이 찍은 b_pt, 카메라 이동 보정)이
 ① 검출된 홀드 위에 있나 (검출률 = 상한)
 ② 닿는 범위 안 홀드가 몇 개인가 (무작위 3개 기준선)
 ③ 단순 규칙(평균 이동 위치에서 가까운 홀드 3개)으로 몇 % 맞나
를 잼. 팔다리는 정답을 준 상태(=어느 팔다리는 맞췄다고 치고 '어디로'만 봄).
사용: python scripts/nm_holdcheck.py   → out/nextmove/holdcheck.json, holdcheck_*.jpg
"""
import os, sys, csv, json
import numpy as np
import pandas as pd
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from prelabel import detect
import nm_dataset as ND

OUT = os.path.join(ROOT, 'out', 'nextmove')
CACHE = os.path.join(OUT, 'holds'); os.makedirs(CACHE, exist_ok=True)
L = ['lh', 'rh', 'lf', 'rf']
TOL = 0.3          # 몸통 단위, 기존 채점과 같은 기준
MARGIN = 0.15      # 박스를 각 변 15% 넓혀서 '홀드 위'로 봄


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(ROOT, 'weights', 'yolov8n-freeclimbs.onnx'), providers=['CPUExecutionProvider'])
    ds = pd.read_pickle(os.path.join(OUT, 'dataset.pkl'))
    src = sorted(f for f in os.listdir(OUT) if f.startswith('sheet_') and f.endswith('.csv'))[-1]
    rows = {(r['video_id'], int(float(r['from_frame']))): r for r in csv.DictReader(open(os.path.join(OUT, src), encoding='utf-8-sig'))
            if r['status'] == 'done'}
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    # 팔다리별 이동량: 평균(규칙용)과 95% 거리(닿는 범위)
    mean = {l: ds[[f'y_{l}_dx', f'y_{l}_dy']].mean().values for l in L}
    reach = {l: np.nanpercentile(np.hypot(ds[f'y_{l}_dx'], ds[f'y_{l}_dy']), 95) for l in L}
    print('닿는 범위(몸통 단위, 이동량 95%):', {l: round(v, 2) for l, v in reach.items()})

    recs, shots = [], 0
    for vid, g in ds.groupby('video_id'):
        info = idx.get(vid)
        path = os.path.join(ROOT, 'out', 'drive_cache', info['drive_id']) if info else ''
        if not os.path.exists(path): continue
        W, H = float(info['width']), float(info['height'])
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # 폰 세로 영상 회전 메타데이터 적용 (라벨러·YOLO 포즈 좌표와 맞춤)
        for _, s in g.iterrows():
            r = rows.get((vid, int(s.from_frame)))
            if r is None: continue
            fa = int(s.from_frame)
            cf = os.path.join(CACHE, f'{vid}_{fa}.npy')
            img = None
            if os.path.exists(cf): boxes = np.load(cf)
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fa); ok, img = cap.read()
                if not ok: continue
                if img.shape[1] != W or img.shape[0] != H: print('크기 다름', vid, img.shape, W, H); continue
                boxes, _, _ = detect(sess, img, 2560, 0.25, 0.45); np.save(cf, boxes)
            T = s.torso_px
            ap, bp = ND.parse_pts(r['a_pt']), ND.parse_pts(r['b_pt'])
            A = {l: None if ap[i] is None else np.array([ap[i][0] * W, ap[i][1] * H]) for i, l in enumerate(L)}
            B = {l: None if bp[i] is None else np.array([bp[i][0] * W, bp[i][1] * H]) for i, l in enumerate(L)}
            moved = [l for l in L if s[f'y_{l}'] == 1]
            still = [B[l] - A[l] for l in L if l not in moved and A[l] is not None and B[l] is not None]
            cam = np.median(still, 0) if still else np.zeros(2)
            ctr = (boxes[:, :2] + boxes[:, 2:]) / 2 if len(boxes) else np.zeros((0, 2))
            pad = (boxes[:, 2:] - boxes[:, :2]) * MARGIN if len(boxes) else np.zeros((0, 2))
            for l in moved:
                if A[l] is None or B[l] is None: continue
                tgt = B[l] - cam                                       # A 프레임 좌표로
                inside = bool(len(boxes) and ((tgt >= boxes[:, :2] - pad) & (tgt <= boxes[:, 2:] + pad)).all(1).any())
                dctr = np.hypot(*(ctr - tgt).T) / T if len(ctr) else np.array([])
                dA = np.hypot(*(ctr - A[l]).T) / T if len(ctr) else np.array([])
                # 후보: 닿는 범위 안, 지금 잡고 있는 홀드(A 점에서 0.15 이내)는 뺌
                cand = np.where((dA <= reach[l]) & (dA > 0.15))[0]
                ok_c = cand[dctr[cand] <= TOL] if len(cand) else cand
                guess = A[l] + mean[l] * T
                rule = cand[np.argsort(np.hypot(*(ctr[cand] - guess).T))][:3] if len(cand) else cand
                recs.append(dict(video_id=vid, frame=fa, limb=l, ct=(r['b_ct'] or '????')[L.index(l)] if len(r['b_ct'] or '') == 4 else '?',
                                 n_holds=len(boxes), n_cand=len(cand), on_box=inside,
                                 near=bool(len(dctr) and dctr.min() <= TOL), in_cand=bool(len(ok_c)),
                                 rand3=min(1.0, 3 / len(cand)) * (len(ok_c) > 0) if len(cand) else 0.0,
                                 rule3=bool(len(rule) and (dctr[rule] <= TOL).any()), dist_nearest=float(dctr.min()) if len(dctr) else np.nan))
                if shots < 6 and img is not None and inside:
                    v = img.copy()
                    for b in boxes.astype(int): cv2.rectangle(v, tuple(b[:2]), tuple(b[2:]), (0, 255, 255), 2)
                    for k in cand: cv2.rectangle(v, tuple(boxes[k, :2].astype(int)), tuple(boxes[k, 2:].astype(int)), (255, 128, 0), 4)
                    cv2.circle(v, tuple(A[l].astype(int)), int(reach[l] * T), (255, 128, 0), 2)
                    cv2.circle(v, tuple(A[l].astype(int)), 14, (0, 0, 255), -1)
                    cv2.drawMarker(v, tuple(tgt.astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 50, 6)
                    cv2.imwrite(os.path.join(OUT, f'holdcheck_{shots}.jpg'), cv2.resize(v, None, fx=0.5, fy=0.5)); shots += 1
        cap.release()
        print(vid, len(recs), flush=True)

    d = pd.DataFrame(recs); d.to_csv(os.path.join(OUT, 'holdcheck.csv'), index=False, encoding='utf-8-sig')
    def summ(x):
        return dict(n=len(x), on_box=x.on_box.mean(), near=x.near.mean(), in_cand=x.in_cand.mean(), n_cand=x.n_cand.median(),
                    rand3=x.rand3.mean(), rule3=x.rule3.mean(), holds=x.n_holds.median())
    res = {'전체': summ(d), '홀드 접촉(H)': summ(d[d.ct == 'H']), '벽 접촉(W)': summ(d[d.ct == 'W']),
           '손': summ(d[d.limb.isin(['lh', 'rh'])]), '발': summ(d[d.limb.isin(['lf', 'rf'])])}
    print(f"\n영상 {d.video_id.nunique()}개, 움직인 팔다리 {len(d)}개 (팔다리는 맞췄다고 치고 '어디로'만)")
    for k, v in res.items():
        print(f"{k:<8} n={v['n']:<4} 도착점이 홀드 박스 위 {v['on_box']:.1%} | 가장 가까운 홀드 0.3 이내 {v['near']:.1%} | "
              f"닿는 범위 후보 안에 있음 {v['in_cand']:.1%} | 후보 수 중앙값 {v['n_cand']:.0f} (화면 홀드 {v['holds']:.0f}) | "
              f"무작위 3개 {v['rand3']:.1%} | 규칙(평균 이동 근처 3개) {v['rule3']:.1%}")
    json.dump(res, open(os.path.join(OUT, 'holdcheck.json'), 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
