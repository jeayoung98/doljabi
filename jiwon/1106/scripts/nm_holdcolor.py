"""홀드 색 재기 (문제 홀드 추정용): holdmap.pkl 의 A 장면마다, 실험에 쓰는 홀드 박스(nm_holdrank VAR) 각각의 대표 색(Lab).
박스 안쪽 60% 영역에서 채도 높은 픽셀의 중앙값 (흰·검·회색 홀드처럼 채도 낮으면 전체 픽셀 중앙값).
결과: out/nextmove/holdcolor.pkl = {(video_id, A프레임): (박스 n×7, Lab n×3)}
사용: python scripts/nm_holdcolor.py
"""
import os, sys, csv, pickle
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import nm_holdrank as R

OUT = os.path.join(ROOT, 'out', 'nextmove')
VAR = 'YOLO + Mask R-CNN 홀드 + 다른 장면'


def box_lab(img, lab, hsv, b):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = b[:4]; cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * 0.3, (y2 - y1) * 0.3
    xa, xb = int(max(0, cx - bw)), int(min(w, cx + bw + 1)); ya, yb = int(max(0, cy - bh)), int(min(h, cy + bh + 1))
    if xb <= xa or yb <= ya: return np.full(3, np.nan)
    L_ = lab[ya:yb, xa:xb].reshape(-1, 3).astype(float); s = hsv[ya:yb, xa:xb, 1].ravel()
    sel = s > 70
    return np.median(L_[sel] if sel.sum() >= 0.2 * len(s) and sel.sum() >= 5 else L_, 0)


def main():
    hm = pickle.load(open(os.path.join(OUT, 'holdmap.pkl'), 'rb'))
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    fn = os.path.join(OUT, 'holdcolor.pkl')
    res = pickle.load(open(fn, 'rb')) if os.path.exists(fn) else {}
    by_vid = {}
    for k in hm: by_vid.setdefault(k[0], []).append(k[1])
    for n, (vid, frames) in enumerate(sorted(by_vid.items())):
        if all((vid, f) in res for f in frames): continue
        cap = cv2.VideoCapture(os.path.join(ROOT, 'out', 'drive_cache', idx[vid]['drive_id']))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        for f in sorted(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            if not ok: continue
            D = R.boxes(hm, (vid, f), VAR)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            res[(vid, f)] = (D, np.array([box_lab(img, lab, hsv, b) for b in D]).reshape(-1, 3))
        cap.release()
        pickle.dump(res, open(fn, 'wb'))
        print(f'{n + 1}/{len(by_vid)} {vid}', flush=True)
    print('done', len(res))


if __name__ == '__main__':
    main()
