"""7단계: 관절 좌표 정리 (전부 자동, 손으로 고치는 건 없음)

조각(piece)마다
1. 23점만 고른다 (몸 17 + 손마다 엄지·검지·새끼)
2. 좌우 통째로 뒤바뀜 바로잡기 (fix_lr 설명 참고)
   - 몸 전체: 조각 대부분이 보는 방향(뒤에서 찍으면 왼어깨가 화면 왼쪽)과 어깨·엉덩이가 둘 다 반대인 프레임은 몸 전체 좌우를 바꾼다
   - 팔·다리·손: 두 팔꿈치(무릎, 손목)가 각각 반대쪽 어깨(엉덩이, 팔꿈치)에 훨씬 가까우면 그 묶음 좌우를 바꾼다
   (시간으로 고치는 방식은 이상한 프레임 하나 뒤가 통째로 뒤집히거나 멀쩡한 쪽을 뒤집는 경우가 있어서 몸 구조로 판단,
    11/04 그림으로 확인)
3. 엄지·새끼 뒤바뀜 바로잡기: 손 삼각형(엄지→검지, 엄지→새끼) 방향이 한 프레임에 뒤집혔다가 3프레임 안에 돌아오고,
   그 사이 팔뚝(팔꿈치→손목) 방향이 거의 안 돌았으면 그 프레임들의 엄지·새끼를 바꾼다
4. 지울 프레임 표시 (지우지 않고 valid=False, 이유는 drop 비트로). 길이 규칙은 '튀었다 돌아오는 것'만 잡는다 (11/04)
   - 카메라가 아래에 고정돼서 높이 올라갈수록 등반자가 작게 찍히고, 벽 쪽으로 뻗은 팔다리는 2D에서 짧아 보인다.
     조각 전체 값과 비교하면 이런 진짜 자세까지 지워져서(시험 영상에서 걸린 프레임 대부분이 멀쩡했음) 주변 시간과 비교한다
   1 몸통 길이가 앞뒤 1초 몸통 길이 가운데 값에서 40% 넘게 벗어남
   2 골반이 튐: 앞뒤 0.5초(합 1초)의 골반 가운데 위치에서 몸통 길이 1.5배 넘게 떨어짐
     (떨어지는 것처럼 한쪽으로 빠르게 계속 움직이는 건 걸리지 않고, 튀었다 돌아오는 것만 걸림)
   4 팔다리 마디가 바로 앞 0.17초(5장) 가운데 값의 1.5배 넘게 길어졌다가 0.1초(3장) 안에 다시 돌아옴
   8 팔다리 마디가 바로 앞 0.17초(5장) 가운데 값의 절반 아래로 짧아졌다가 0.1초(3장) 안에 다시 돌아옴
     4·8 둘 다 길이가 한 번에 몸통 길이의 0.35배 넘게 변해야 함. 8은 원래 몸통 길이의 0.3배보다 짧게 보이던 마디는 뺀다
     (벽 쪽으로 뻗어 짧게 보이는 마디는 조금만 흔들려도 비율로는 1.5배·절반이 돼서)
   16 관절 점수가 낮음: 어깨·팔꿈치·손목·엉덩이·무릎·발목 12점 평균 < 0.3
5. 영상마다 카메라 방향 정면/비스듬/측면 (11/04: 정면 0~30도, 비스듬 30~60도, 측면 60도 넘음)
   자동으로는 어깨 폭 ÷ 몸통 길이의 가운데 값이 0.5 이상 정면, 0.3 미만 측면, 사이는 애매 (엉덩이 폭 비율도 같이 저장)
   기준: 대부분 영상이 0.5~0.7. 비스듬히 30도면 약 0.54, 60도면 약 0.31 (cos). 애매는 그림을 보고 정면/비스듬/측면으로 정함
   어깨 폭은 사람 자세라, 카메라가 벽을 마주 보는데 사람 자세만 옆인 영상은 VIEW_OVERRIDE로 정면 (11/04)
   비스듬은 측면처럼 기본 학습·채점에서 빼고 10단계 비교 때만 넣는다

결과: out/pose_clean/<영상>.npz + clean_log.csv
사용: python clean_pose.py [영상 stem ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "out" / "pose_rtmw"
OUT = ROOT / "out" / "pose_clean"

# 133점(COCO-WholeBody) 중 쓰는 23점
ORDER = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 22, 17, 20, 94, 96, 108, 115, 117, 129]
NAMES = ["코", "왼어깨", "오른어깨", "왼팔꿈치", "오른팔꿈치", "왼손목", "오른손목", "왼엉덩이", "오른엉덩이",
         "왼무릎", "오른무릎", "왼발목", "오른발목", "왼뒤꿈치", "오른뒤꿈치", "왼발끝", "오른발끝",
         "왼엄지", "왼검지", "왼새끼", "오른엄지", "오른검지", "오른새끼"]
SH, HIP = (1, 2), (7, 8)
# 좌우를 같이 바꾸는 묶음 (왼쪽 번호, 오른쪽 번호)
GROUPS = {
    "몸전체": [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)],
    "팔": [(3, 4), (5, 6), (17, 20), (18, 21), (19, 22)],
    "손": [(5, 6), (17, 20), (18, 21), (19, 22)],
    "다리": [(9, 10), (11, 12), (13, 14), (15, 16)],
}
# 팔·손·다리 묶음이 붙어 있어야 할 곳: (묶음, 끝 쪽 왼/오른 점, 붙는 곳 왼/오른 점)
ANCHOR = [("팔", (3, 4), (1, 2)), ("다리", (9, 10), (7, 8)), ("손", (5, 6), (3, 4))]
HANDS = [(17, 18, 19, 3, 5), (20, 21, 22, 4, 6)]  # 엄지, 검지, 새끼, 팔꿈치, 손목
LIMBS = [(1, 3), (3, 5), (2, 4), (4, 6), (7, 9), (9, 11), (8, 10), (10, 12)]  # 위팔, 아래팔, 허벅지, 정강이
CORE = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

TORSO_DEV = 0.4
JUMP_TORSO = 1.5
LIMB_LONG_SPIKE = 1.5
LIMB_SHORT = 0.5
LIMB_JUMP = 0.35  # 마디 길이가 한 번에 몸통 길이의 이 배수 넘게 변해야 '튐'
SCORE_MIN = 0.3
NOSE_FACE = 0.85  # 코 점수가 이보다 높으면 얼굴이 보이는(카메라 쪽을 본) 프레임
VIEW_FRONT, VIEW_SIDE = 0.5, 0.3  # 어깨 폭 ÷ 몸통 길이: 이상이면 정면, 미만이면 측면
# 정면/비스듬/측면은 카메라 방향(영상마다)이다. 카메라가 벽을 마주 보는데 사람만 옆으로 서서 측면처럼 나온 영상은 정면 (11/04)
# 전체 화면을 보고 정한 것. 애매 24개를 눈으로 보고 적은 답도 여기에 더한다
VIEWS = ("정면", "비스듬", "측면") # 사람이 정하는 값 (비스듬 = 30~60도, 11/04)
VIEW_OVERRIDE = {
    "20261102_115407": "정면",  # 모서리 벽을 마주 보고 찍음, 사람이 모서리에서 옆으로 섬
    "IMG_7110": "정면",
    "IMG_7381": "정면",
    # 애매 24개 눈으로 본 판단 (11/04, out/pose_clean/check/정면측면_애매.csv)
    "20261026_210034": "정면", "IMG_7328": "정면", "20250903_144008": "정면", "20261102_103659": "정면",
    "20261102_115212": "정면", "20250627_160647": "정면",
    "IMG_7410": "비스듬", # CSV엔 정면, 확신 없다는 메모 → '고민되면 비스듬' (11/04)
    "IMG_7075": "비스듬", "IMG_7072": "비스듬", "20261102_102644": "비스듬", "20261102_114921": "비스듬",
    "20261102_102206": "비스듬", "20261102_110002": "비스듬", "20261102_113125": "비스듬", "IMG_7074": "비스듬",
    "20261102_105839": "비스듬", "IMG_7268": "비스듬", "IMG_7085": "비스듬", "20261102_115036": "비스듬",
    "ㅇㄹㄹ8": "비스듬", "ㅇㄹㄹ9": "비스듬",
    "IMG_7066": "측면", "IMG_7067": "측면", "IMG_7065": "측면",
}
assert set(VIEW_OVERRIDE.values()) <= set(VIEWS)


def view_of(r):
    if not np.isfinite(r):
        return "애매"
    return "정면" if r >= VIEW_FRONT else "측면" if r < VIEW_SIDE else "애매"


def torso_len(xy):
    return np.linalg.norm(xy[:, SH].mean(1) - xy[:, HIP].mean(1), axis=1)


def swap_rows(xy, sc, rows, pairs):
    L = [a for a, _ in pairs]
    R = [b for _, b in pairs]
    xy[rows[:, None], L + R] = xy[rows[:, None], R + L]
    sc[rows[:, None], L + R] = sc[rows[:, None], R + L]


def fix_lr(xy, sc, tm):
    """좌우 뒤바뀜 → 묶음별 바꾼 프레임 수. 시간이 아니라 몸 구조로 판단한다 (프레임마다)
    - 몸 전체: 조각 대부분이 한 방향(예: 뒤에서 찍으면 왼어깨가 화면 왼쪽)을 보는데 이 프레임만
      어깨와 엉덩이가 둘 다 반대면 몸 전체 좌우를 바꾼다. 측면처럼 방향이 뚜렷하지 않은 조각은 손대지 않는다
      (등반 중에는 거의 늘 벽을 보고 있어서 어깨·엉덩이가 동시에 반대가 되는 건 모델이 앞뒤를 헷갈린 것.
       이때 모델은 대개 팔다리까지 통째로 뒤집는다: 어깨·엉덩이만 바꾸면 엉덩이와 무릎이 꼬임, 11/04 그림으로 확인)
    - 팔: 두 팔꿈치가 각각 반대쪽 어깨에 훨씬 가까우면 팔 묶음(팔꿈치·손목·손) 좌우를 바꾼다
    - 다리: 두 무릎이 각각 반대쪽 엉덩이에 훨씬 가까우면 다리 묶음(무릎·발목·뒤꿈치·발끝)을 바꾼다
    - 손: 두 손목이 각각 반대쪽 팔꿈치에 훨씬 가까우면 손 묶음(손목·손 3점)을 바꾼다
    (앞뒤 프레임과 비교해 시간으로 고치는 방식은 이상한 프레임 하나 뒤가 통째로 뒤집히거나 멀쩡한 쪽을 뒤집어서 버림, 11/04 그림으로 확인)"""
    n_fix = {k: 0 for k in GROUPS}
    dx = np.stack([xy[:, 2, 0] - xy[:, 1, 0], xy[:, 8, 0] - xy[:, 7, 0]], 1)  # 오른쪽 - 왼쪽 (어깨, 엉덩이)
    o = np.where(np.abs(dx) > 0.1 * tm, np.sign(dx), 0)
    s = o.mean(1)
    dom = s[s != 0].mean() if (s != 0).any() else 0.0
    if abs(dom) >= 0.5:
        # 코 점수가 아주 높으면(0.85 넘음) 진짜로 카메라 쪽을 본 것 (바닥에 내려와 돌아섬 등)이라 그대로 둔다.
        # 등만 보이는 프레임에서도 모델은 코를 0.6~0.8로 찍어서, 그보다 확실히 높을 때만 얼굴이 보인다고 봄 (11/04 확인)
        rows = np.flatnonzero((o * np.sign(dom) == -1).all(1) & (sc[:, 0] <= NOSE_FACE))
        swap_rows(xy, sc, rows, GROUPS["몸전체"])
        n_fix["몸전체"] = len(rows)
    for name, (eL, eR), (aL, aR) in ANCHOR:
        keep = np.linalg.norm(xy[:, eL] - xy[:, aL], axis=1) + np.linalg.norm(xy[:, eR] - xy[:, aR], axis=1)
        swap = np.linalg.norm(xy[:, eL] - xy[:, aR], axis=1) + np.linalg.norm(xy[:, eR] - xy[:, aL], axis=1)
        rows = np.flatnonzero((swap < 0.6 * keep) & (keep > 0.3 * tm))
        swap_rows(xy, sc, rows, GROUPS[name])
        n_fix[name] = len(rows)
    return n_fix


def fix_thumb(xy, sc, tm):
    """엄지·새끼 뒤바뀜: 손 삼각형 방향이 한 프레임에 뒤집혔다가 3프레임 안에 돌아오고 팔뚝은 거의 안 돌았으면 되돌림"""
    total = 0
    n = len(xy)
    for th, ix, pk, el, wr in HANDS:
        for _ in range(2):  # 바꾼 뒤 다시 보면 이어서 뒤집힌 게 드러날 수 있어서 한 번 더
            v1, v2 = xy[:, ix] - xy[:, th], xy[:, pk] - xy[:, th]
            cr = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
            sin = cr / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
            big = (np.abs(sin) > 0.3) & (np.linalg.norm(v1, axis=1) > 0.05 * tm) & (np.linalg.norm(v2, axis=1) > 0.05 * tm)
            s = np.where(big, np.sign(cr), 0)
            fa = xy[:, wr] - xy[:, el]
            ang = np.degrees(np.arctan2(fa[:, 1], fa[:, 0]))
            t = 1
            while t < n - 1:
                if s[t] != 0 and s[t - 1] != 0 and s[t] != s[t - 1]:
                    back = [k for k in range(1, 4) if t + k < n and s[t + k] == s[t - 1]]
                    if back:
                        k = back[0]
                        turn = np.abs((ang[t:t + k] - ang[t - 1] + 180) % 360 - 180).max()
                        if turn < 30:
                            xy[t:t + k, [th, pk]] = xy[t:t + k, [pk, th]]
                            sc[t:t + k, [th, pk]] = sc[t:t + k, [pk, th]]
                            s[t:t + k] = s[t - 1]
                            total += k
                            t += k
                            continue
                t += 1
    return total


def rolling_median(a, half):
    """a: (T, 2), 앞뒤 half장 창의 가운데 값 (끝에서는 끝 값을 늘여서 채움)"""
    pad = np.pad(a, ((half, half), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1, axis=0)  # (T, 2, 창)
    return np.median(win, axis=2)


def drop_flags(xy, sc, tm, rows_per_s):
    T = len(xy)
    drop = np.zeros(T, np.uint8)
    tl = torso_len(xy)
    one = max(1, int(round(rows_per_s)))
    tl_loc = rolling_median(tl[:, None], one)[:, 0]  # 앞뒤 1초 몸통 길이 가운데 값
    drop[np.abs(tl - tl_loc) > TORSO_DEV * tl_loc] |= 1
    pel = xy[:, HIP].mean(1)
    half = max(1, int(round(0.5 * rows_per_s)))
    dev = np.linalg.norm(pel - rolling_median(pel, half), axis=1)
    drop[dev > JUMP_TORSO * tm] |= 2
    w = max(2, int(round(rows_per_s / 6)))  # 약 0.17초
    back = max(1, int(round(0.1 * rows_per_s)))  # 0.1초 안에 돌아와야 '튐'
    for a, b in LIMBS:
        ln = np.linalg.norm(xy[:, a] - xy[:, b], axis=1)
        if T <= w:
            continue
        prev = np.median(np.lib.stride_tricks.sliding_window_view(ln[:-1], w), axis=1)  # t-w..t-1의 가운데 값
        # 길어짐: 앞 0.17초 가운데 값의 1.5배 넘게, 그리고 몸통 길이의 0.35배 넘게 늘었다가 0.1초 안에 1.2배 아래로 돌아옴
        # (짧게 보이던 마디는 조금만 흔들려도 1.5배가 돼서 늘어난 길이로도 거른다)
        big = ln[w:] - prev > LIMB_JUMP * tl_loc[w:]
        for i in np.flatnonzero((ln[w:] > LIMB_LONG_SPIKE * prev) & big):
            t = i + w
            ok = [k for k in range(1, back + 1) if t + k < T and ln[t + k] <= 1.2 * prev[i]]
            if ok:
                drop[t:t + ok[0]] |= 4
        # 짧아짐: 원래 잘 보이던 마디(몸통의 0.3배 이상)가 절반 아래로 줄었다가 0.1초 안에 0.8배 위로 돌아옴
        # (벽 쪽으로 뻗어서 원래 짧게 보이던 마디는 조금만 흔들려도 절반이 돼서 뺀다)
        seen = (prev >= 0.3 * tl_loc[w:]) & (prev - ln[w:] > LIMB_JUMP * tl_loc[w:])
        for i in np.flatnonzero((ln[w:] < LIMB_SHORT * prev) & seen):
            t = i + w
            ok = [k for k in range(1, back + 1) if t + k < T and ln[t + k] >= 0.8 * prev[i]]
            if ok:
                drop[t:t + ok[0]] |= 8
    drop[sc[:, CORE].mean(1) < SCORE_MIN] |= 16
    return drop


def clean_one(f):
    z = np.load(f)
    fps, step = float(z["fps"]), int(z["step"])
    rows_per_s = fps / step
    xy_all = z["kps"][:, ORDER].astype(np.float32).copy()
    sc_all = z["scores"][:, ORDER].astype(np.float32).copy()
    piece = z["piece"]
    pieces = json.loads(str(z["pieces"]))
    drop = np.zeros(len(piece), np.uint8)
    fixes = {"몸전체": 0, "팔": 0, "손": 0, "다리": 0, "엄지새끼": 0}
    for p in pieces:
        m = np.flatnonzero(piece == p["piece"])
        if len(m) < 2:
            continue
        xy, sc = xy_all[m], sc_all[m]
        tm = float(np.median(torso_len(xy)))
        for k, v in fix_lr(xy, sc, tm).items():
            fixes[k] += v
        fixes["엄지새끼"] += fix_thumb(xy, sc, tm)
        xy_all[m], sc_all[m] = xy, sc
        drop[m] = drop_flags(xy, sc, tm, rows_per_s)
    valid = drop == 0
    # 정면·측면: 쓸 수 있는 라벨 조각(seg) 프레임에서 어깨 폭·엉덩이 폭 ÷ 몸통 길이 가운데 값
    seg_ids = [p["piece"] for p in pieces if p["kind"] == "seg"]
    use = valid & np.isin(piece, seg_ids)
    if use.sum() < 10:
        use = valid
    tl = torso_len(xy_all[use])
    sh_r = float(np.median(np.linalg.norm(xy_all[use, 1] - xy_all[use, 2], axis=1) / tl)) if use.any() else np.nan
    hip_r = float(np.median(np.linalg.norm(xy_all[use, 7] - xy_all[use, 8], axis=1) / tl)) if use.any() else np.nan
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f.name, fps=fps, step=step, frame=z["frame"], msec=z["msec"], piece=piece,
                        pieces=z["pieces"], lost=z["lost"], kp=xy_all, score=sc_all.astype(np.float16), valid=valid, drop=drop,
                        names=np.array(NAMES), shoulder_ratio=sh_r, hip_ratio=hip_r, view=VIEW_OVERRIDE.get(f.stem, view_of(sh_r)),
                        source=str(z["code"]) if "code" in z.files else "extract_rtmw v1")
    segm = np.isin(piece, seg_ids)
    row = dict(file=f.stem, frames=len(piece), seg_frames=int(segm.sum()), seg_valid=round(float(valid[segm].mean()), 3) if segm.any() else np.nan,
               **{f"drop_{k}": int(((drop & b) > 0)[segm].sum()) for k, b in
                  [("몸통", 1), ("골반튐", 2), ("마디김", 4), ("마디짧아짐", 8), ("점수낮음", 16)]},
               **{f"fix_{k}": v for k, v in fixes.items()},
               shoulder_ratio=round(sh_r, 3), hip_ratio=round(hip_r, 3), view=VIEW_OVERRIDE.get(f.stem, view_of(sh_r)),
               source=str(z["code"]) if "code" in z.files else "extract_rtmw v1")
    return row


def main(only):
    files = sorted(SRC.glob("*.npz"))
    if only:
        files = [f for f in files if f.stem in only]
    rows = []
    for i, f in enumerate(files, 1):
        rows.append(clean_one(f))
        if i % 20 == 0:
            print(i, len(files), flush=True)
    log = pd.DataFrame(rows)
    out = OUT / "clean_log.csv"
    if only and out.exists():
        old = pd.read_csv(out)
        log = pd.concat([old[~old.file.isin(log.file)], log])
    log.sort_values("file").to_csv(out, index=False, encoding="utf-8-sig")
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(set(sys.argv[1:]))
