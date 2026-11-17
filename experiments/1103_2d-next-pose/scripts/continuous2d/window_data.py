"""8단계: 창(입력·정답 묶음) 하나를 모델 입력으로 바꾸는 함수. 10단계 학습 코드가 이걸 부른다

- 입력: 과거 1초 30장 (input end = e, e-29 ~ e). 첫 장의 속도를 내려고 e-30 한 장을 더 읽는다
- 정답: 3·8·15·30장 뒤 (0.1·0.25·0.5·1초). 쓰는 영상이 모두 30fps 근처(29.87~30.03), 한 장씩 뽑아서 장 수 = 시간
- 원점: 입력 마지막 장(e)의 골반 가운데 (묶음마다 고정) / 크기: 입력 30장 몸통 길이의 가운데 값을 1로
- 속도: 앞 장과의 위치 차이 × 30 (1초당 이동, 위치와 같은 단위)
- 점: 25점 (23점 + 왼귀·오른귀). 23점 모델은 EARS를 빼고 쓴다
- 정답 4개 중 못 쓰는 것(지운 장·메운 장)이 있다 (11/05). target_ok로 고르고 그 정답만 손실·채점에서 뺀다.
  못 쓰는 정답 자리의 target은 NaN(메우지 못한 장)이거나 직선으로 메운 값이라 그대로 쓰면 안 됨
"""
import numpy as np

OFFSETS = (3, 8, 15, 30)
N_IN = 30
RATE = 30.0
SH, HIP = (1, 2), (7, 8)
EARS = (23, 24)
NAMES = ["코", "왼어깨", "오른어깨", "왼팔꿈치", "오른팔꿈치", "왼손목", "오른손목", "왼엉덩이", "오른엉덩이",
         "왼무릎", "오른무릎", "왼발목", "오른발목", "왼뒤꿈치", "오른뒤꿈치", "왼발끝", "오른발끝",
         "왼엄지", "왼검지", "왼새끼", "오른엄지", "오른검지", "오른새끼", "왼귀", "오른귀"]


def torso_len(xy):
    return np.linalg.norm(xy[..., SH, :].mean(-2) - xy[..., HIP, :].mean(-2), axis=-1)


def make_window(kp, e, offsets=OFFSETS, n_in=N_IN, rate=RATE):
    """kp: (프레임, 25, 2) 원본 픽셀 좌표 (한 조각 또는 이어 붙인 전체), e: 입력 마지막 장 번호
    돌려주는 것: pos (30,25,2), vel (30,25,2), target (4,25,2), origin (2,), torso (스칼라)
    target은 위치(같은 원점·크기). 변화량으로 학습할 때는 target - pos[-1]"""
    x = kp[e - n_in:e + 1].astype(np.float32)
    origin = kp[e, HIP].mean(0).astype(np.float32)
    torso = float(np.median(torso_len(x[1:])))
    pos = (x - origin) / torso
    vel = np.diff(pos, axis=0) * rate
    target = (kp[[e + k for k in offsets]].astype(np.float32) - origin) / torso
    return pos[1:], vel, target, origin, torso


def target_ok(valid, e, offsets=OFFSETS):
    """valid: frames.npz의 valid (정답으로 쓸 수 있는 장, 메운 장은 False). 돌려주는 것: (4,) 정답마다 쓸 수 있나"""
    return valid[[e + k for k in offsets]]
