"""포즈 모델 비교에 같이 쓰는 것: 점 대응표, 모델 불러오기, 사람 상자 고르기."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

try:
    ort.preload_dlls()  # pip로 깐 CUDA·cuDNN DLL을 먼저 올린다
except Exception:
    pass

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from rtmlib import YOLOX, RTMPose

ROOT = Path(__file__).resolve().parents[2]
MP_MODEL = ROOT / "models" / "pose_landmarker_heavy.task"

DET_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
POSE_URLS = {
    "RTMW-l": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip",
    "DWPose-l": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-l_simcc-ucoco_dw-ucoco_270e-256x192-4d6dfc62_20230728.zip",
}

# 비교에 쓰는 점: MediaPipe 번호 → COCO-WholeBody(133점) 번호
# 손은 너클 기준 (검지·새끼 뿌리 관절, 엄지 중간 마디), 발끝은 엄지발가락
MP_IDS = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
WB_OF_MP = {
    0: 0, 11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10,
    17: 91 + 17, 18: 112 + 17,   # 새끼 너클
    19: 91 + 5, 20: 112 + 5,     # 검지 너클
    21: 91 + 3, 22: 112 + 3,     # 엄지 중간 마디
    23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16,
    29: 19, 30: 22,              # 뒤꿈치
    31: 17, 32: 20,              # 발끝 = 엄지발가락
}
IDX = {m: i for i, m in enumerate(MP_IDS)}  # MediaPipe 번호 → 배열 위치

GROUPS = {
    "몸통": [11, 12, 23, 24],
    "팔": [13, 14, 15, 16],
    "손": [17, 18, 19, 20, 21, 22],
    "다리": [25, 26, 27, 28],
    "발": [29, 30, 31, 32],
}

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
         (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22)]


def load_rtm(device="cuda"):
    det = YOLOX(DET_URL, model_input_size=(640, 640), backend="onnxruntime", device=device)
    poses = {name: RTMPose(url, model_input_size=(192, 256), backend="onnxruntime", device=device)
             for name, url in POSE_URLS.items()}
    return det, poses


def wb_to_ours(kp, sc):
    """(133,2),(133,) → (23,3) [x, y, score]"""
    out = np.full((len(MP_IDS), 3), np.nan)
    for m, w in WB_OF_MP.items():
        out[IDX[m]] = [kp[w, 0], kp[w, 1], sc[w]]
    return out


def mp_landmarker():
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MP_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=3,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def mp_run(lm, frame_bgr, crop, ts_ms, prev_hip=None):
    """고정 크롭에 MediaPipe heavy를 돌리고 원본 픽셀 (23,3)으로. 여러 명이면 앞 프레임 골반과 가까운 사람."""
    x0, y0, x1, y1 = crop
    img = mp.Image(image_format=mp.ImageFormat.SRGB,
                   data=np.ascontiguousarray(cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)))
    res = lm.detect_for_video(img, int(ts_ms))
    poses = res.pose_landmarks or []
    if not poses:
        return None
    w, h = x1 - x0, y1 - y0
    cands = []
    for p in poses:
        arr = np.array([[p[m].x * w + x0, p[m].y * h + y0, p[m].visibility] for m in MP_IDS])
        cands.append(arr)
    if len(cands) == 1 or prev_hip is None:
        hips = [np.nanmean(c[[IDX[23], IDX[24]], :2], axis=0) for c in cands]
        k = int(np.argmin([hh[1] for hh in hips])) if prev_hip is None else 0
    else:
        hips = [np.nanmean(c[[IDX[23], IDX[24]], :2], axis=0) for c in cands]
        k = int(np.argmin([np.linalg.norm(hh - prev_hip) for hh in hips]))
    return cands[k]


def pick_box(boxes, prev_center=None):
    """등반자 상자: 처음엔 화면에서 가장 높이 있는 사람, 그다음엔 앞 프레임과 가장 가까운 사람."""
    if boxes is None or len(boxes) == 0:
        return None
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    if prev_center is None:
        k = int(np.argmin(centers[:, 1]))
    else:
        k = int(np.argmin(np.linalg.norm(centers - prev_center, axis=1)))
    return boxes[k]


def best_box_by_score(frame, boxes, pose_model):
    """벽의 볼륨이 사람으로 잡히는 일이 있어서, 후보마다 관절을 찾아 보고 몸 관절 점수가 가장 높은 상자를 고른다."""
    if boxes is None or len(boxes) == 0:
        return None, 0.0
    best, best_s = None, -1.0
    for b in boxes[:6]:
        _, sc = pose_model(frame, bboxes=[b])
        s = float(np.mean(sc[0][5:17]))  # 어깨~발목
        if s > best_s:
            best, best_s = b, s
    return best, best_s


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def draw(img, pts, color, thick=2):
    for a, b in BONES:
        pa, pb = pts[IDX[a]], pts[IDX[b]]
        if np.isfinite(pa[:2]).all() and np.isfinite(pb[:2]).all():
            cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, thick)
    for m in [17, 18, 19, 20, 21, 22, 29, 30, 31, 32]:
        p = pts[IDX[m]]
        if np.isfinite(p[:2]).all():
            c = (0, 0, 255) if m in (21, 22) else color  # 엄지는 빨간 점
            cv2.circle(img, (int(p[0]), int(p[1])), 4, c, -1)
    return img
