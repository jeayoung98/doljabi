"""홀드별 색(Lab) 뽑기 → seg/data/server/<video_id>/hold_colors.json ([L, a, b] 홀드 순서대로, 0~255 OpenCV Lab)

영상에서 프레임 9장을 고르게 뽑아 기준 화면으로 맞춘 뒤(흔들린 영상은 서버 보정 행렬) 픽셀별 중앙값 → 등반자가 지워진 배경.
홀드 외곽선 안쪽(2px 깎음) 픽셀의 Lab 중앙값이 그 홀드 색.

  python seg/hold_colors.py [--check video_id]   # --check: 홀드를 자기 색으로 칠한 확인 그림
"""
import argparse, json, os
import numpy as np, pandas as pd, cv2
import next_move_holds as NH

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.environ.get('DOLJ_OUT', os.path.join(HERE, 'data'))   # yolo_pose/, drive_cache/(영상) 가 있는 폴더
ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def background(path, W, H, motion, cam, n=9):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    rot = ROT.get(int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360)
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); imgs = []
    fr = cam.frame_idx.to_numpy(); Hs = cam[[f'h{i}' for i in range(9)]].ffill().bfill().to_numpy().reshape(-1, 3, 3)
    for f in np.linspace(0, N - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
        if not ok: continue
        if rot is not None: img = cv2.rotate(img, rot)
        if img.shape[:2] != (H, W): return None
        if motion == 'registered': img = cv2.warpPerspective(img, Hs[min(int(np.searchsorted(fr, f)), len(Hs) - 1)], (W, H))
        imgs.append(img)
    return np.median(np.stack(imgs), 0).astype(np.uint8) if imgs else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', default='')
    a = ap.parse_args()
    idx = pd.read_csv(os.path.join(P, 'yolo_pose/index.csv')).set_index('video_id')
    done = 0
    for v in sorted(os.listdir(NH.SRV)):
        d = os.path.join(NH.SRV, v)
        if not os.path.isdir(d) or (a.check and v != a.check) or not NH.load_holds(v, idx.loc[v].frames): continue
        path = os.path.join(P, 'drive_cache', str(idx.loc[v].drive_id))
        if not os.path.exists(path): print(v, '영상 없음'); continue
        meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
        bg = background(path, int(idx.loc[v].width), int(idx.loc[v].height), meta.get('camera_motion'), pd.read_parquet(os.path.join(d, 'camera.parquet')).sort_values('frame_idx'))
        if bg is None: print(v, '크기/회전 안 맞음'); continue
        lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB); polys, _ = NH.load_holds(v, idx.loc[v].frames); cols = []
        for c in polys:
            m = np.zeros(bg.shape[:2], np.uint8); cv2.fillPoly(m, [c.astype(np.int32)], 1); m = cv2.erode(m, np.ones((5, 5), np.uint8))
            px = lab[m > 0]; cols.append(np.median(px, 0).tolist() if len(px) else [np.nan] * 3)
        json.dump(cols, open(os.path.join(d, 'hold_colors.json'), 'w'))
        done += 1
        if a.check:
            out = bg.copy()
            for c, col in zip(polys, cols):
                if np.isnan(col).any(): continue   # 외곽선이 너무 작아 깎고 나니 픽셀이 없는 홀드
                bgr = cv2.cvtColor(np.uint8([[col]]), cv2.COLOR_LAB2BGR)[0, 0].tolist()
                cv2.fillPoly(out, [c.astype(np.int32)], bgr); cv2.polylines(out, [c.astype(np.int32)], True, (255, 255, 255), 1)
            s = 700 / max(out.shape[:2])
            cv2.imwrite(os.path.join(os.environ.get('CHECK_DIR', '.'), f'colors_{v}.jpg'), np.hstack([cv2.resize(bg, None, fx=s, fy=s), cv2.resize(out, None, fx=s, fy=s)]))
    print('홀드 색 저장', done, '개 영상')


if __name__ == '__main__':
    main()
