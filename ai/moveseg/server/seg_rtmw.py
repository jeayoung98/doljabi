"""(서버용) 영상 전체 구간 RTMW-x 추출. 등반자 상자는 라벨 툴 YOLO-pose CSV(이미 등반자만 있음)에서 만든다.

  ~/pose_cmp/venv/bin/python seg_rtmw.py 영상 yolo.csv 출력.npz [--max-frames N]

출력 npz: frame (N,) 원본 프레임 번호, kps (N,133,2) px, scores (N,133), box (N,4), width, height, fps, step
YOLO CSV와 같은 프레임만 뽑는다(라벨 툴과 같은 ~30fps 간격).
"""
import argparse, csv, time
import numpy as np, cv2
import onnxruntime; onnxruntime.preload_dlls()
from rtmlib import RTMPose

RTMW = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
KP = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
      'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']

ap = argparse.ArgumentParser()
ap.add_argument('video'); ap.add_argument('yolo_csv'); ap.add_argument('out')
ap.add_argument('--max-frames', type=int, default=0)
ap.add_argument('--size', default='', help='라벨 툴 기준 가로x세로. 영상 크기가 다르면 멈춤 (회전 문제 확인용)')
a = ap.parse_args()

rows = list(csv.DictReader(open(a.yolo_csv, encoding='utf-8')))   # 서버 venv에 pandas가 없어서 csv로 읽음
AREA = np.prod([int(s) for s in a.size.split('x')]) if a.size else np.inf
num = lambda r, k: float(r[k]) if r[k] not in ('', None) else np.nan
x = np.array([[num(r, k + '_x') for k in KP] for r in rows]); y = np.array([[num(r, k + '_y') for k in KP] for r in rows])
c = np.nan_to_num(np.array([[num(r, k + '_conf') for k in KP] for r in rows]))
# 라벨 툴은 못 찾은 점을 (0,0)으로 저장하고 신뢰도가 0.3을 넘기도 함 → 상자가 화면 끝까지 늘어나던 버그.
# (0,0) 점과 얼굴 점(0~4)은 빼고 어깨~발목만으로 상자를 만든다.
ok = (c >= 0.3) & ~((x == 0) & (y == 0)) & np.isfinite(x) & np.isfinite(y)
ok[:, :5] = False
boxes = {}
for i, f in enumerate(int(r['frame']) for r in rows):
    if ok[i].sum() < 4: continue
    x1, x2, y1, y2 = x[i, ok[i]].min(), x[i, ok[i]].max(), y[i, ok[i]].min(), y[i, ok[i]].max()
    m = 0.2 * max(x2 - x1, y2 - y1)                       # 손끝·발끝이 상자 밖으로 안 나가게 여유
    if (x2 - x1) * (y2 - y1) > 0.25 * AREA: continue      # YOLO가 튄 프레임(상자가 화면 4분의 1 넘음) 건너뜀
    boxes[int(f)] = [x1 - m, y1 - m, x2 + m, y2 + m]
want = sorted(boxes) if not a.max_frames else sorted(boxes)[:a.max_frames]
last = want[-1] if want else -1

rtm = RTMPose(RTMW, model_input_size=(288, 384), backend="onnxruntime", device="cuda")
cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
F, K, S, B = [], [], [], []; t_dec = t_rtm = 0.0; i = 0; wset = set(want); shape = None
while i <= last:
    t0 = time.time(); okf, img = cap.read(); t_dec += time.time() - t0
    if not okf: break
    shape = img.shape[:2]
    if a.size and i == 0 and f'{shape[1]}x{shape[0]}' != a.size:
        raise SystemExit(f'크기 다름: 영상 {shape[1]}x{shape[0]} vs 라벨 툴 {a.size} → 건너뜀')
    if i in wset:
        b = boxes[i]; t0 = time.time(); p, s = rtm(img, bboxes=[b]); t_rtm += time.time() - t0
        F.append(i); K.append(p[0]); S.append(s[0]); B.append(b)
    i += 1
cap.release()
np.savez_compressed(a.out, frame=np.array(F), kps=np.array(K, np.float32), scores=np.array(S, np.float16), box=np.array(B, np.float32),
                    width=shape[1], height=shape[0], fps=fps, model='rtmw-x-384x288')
n = len(F)
print(f'{a.video.split("/")[-1]} 영상 {shape[1]}x{shape[0]} {fps:.1f}fps, 읽은 프레임 {i}, RTMW {n}장 | 디코딩 {t_dec:.1f}s ({t_dec / max(i, 1) * 1000:.1f}ms/장) '
      f'RTMW {t_rtm:.1f}s ({t_rtm / max(n, 1) * 1000:.1f}ms/장)', flush=True)
