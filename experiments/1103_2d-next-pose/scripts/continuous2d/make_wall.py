"""13단계 ①: 영상마다 등반자 없는 빈 벽 사진 한 장 만들기 (홀드 검출을 여기에 돌린다)

- 영상 전체에서 프레임 K장을 고르게 뽑고, 사람 찾기로 잡힌 사람 상자(조금 넓혀서)는 가린다
- 픽셀마다 가리지 않은 값들의 가운데 값(중앙값) = 벽. 사람은 움직이니까 지워진다
- 원본 해상도 그대로 저장 (관절 픽셀 좌표와 같은 기준)
- 확인용 기록: 결과 사진에 사람이 남았나, 끝까지 한 번도 안 보인 곳 비율, 카메라가 움직였나(프레임과 결과의 차이)
결과: out/wall/<영상>.jpg + wall_log.csv. 이미 있는 영상은 건너뛴다
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pose_common import ROOT, load_rtm  # noqa: E402

VIDEO_DIR = Path(r"H:\내 드라이브\돌잡이_영상\03_작업완료")
OUT = ROOT / "out" / "wall"
K = 40          # 뽑는 프레임 수
PAD = 0.15      # 사람 상자를 이만큼 넓혀서 가림
STRIP = 96      # 메모리 아끼려고 이 줄 수씩 나눠 계산


def masked_median(frames, masks):
    """frames (K,H,W,3) uint8, masks (K,H,W) True=가림 → (H,W,3) 중앙값, 한 번도 안 보인 픽셀 비율"""
    k, h, w, _ = frames.shape
    out = np.empty((h, w, 3), np.uint8)
    never = 0
    for r0 in range(0, h, STRIP):
        r1 = min(h, r0 + STRIP)
        v = frames[:, r0:r1].reshape(k, -1, 3).transpose(1, 2, 0).astype(np.uint16)  # (P,3,K)
        m = masks[:, r0:r1].reshape(k, -1).T                                          # (P,K)
        cnt = (~m).sum(1)
        zero = cnt == 0
        never += int(zero.sum())
        m2 = m.copy()
        m2[zero] = False  # 한 번도 안 보인 곳은 그냥 전체 중앙값
        cnt[zero] = k
        v[np.broadcast_to(m2[:, None, :], v.shape)] = 999
        v.sort(axis=2)
        idx = ((cnt - 1) // 2)[:, None, None]
        med = np.take_along_axis(v, np.broadcast_to(idx, (v.shape[0], 3, 1)), axis=2)[..., 0]
        out[r0:r1] = med.reshape(r1 - r0, w, 3).astype(np.uint8)
    return out, never / (h * w)


def make(name, det):
    cap = cv2.VideoCapture(str(VIDEO_DIR / name))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = np.linspace(2, max(2, n - 3), K).astype(int)
    frames, masks = [], []
    for f in want:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        m = np.zeros((h, w), bool)
        boxes = det(fr)
        for b in [] if boxes is None else boxes:
            px, py = PAD * (b[2] - b[0]), PAD * (b[3] - b[1])
            x0, y0 = int(max(0, b[0] - px)), int(max(0, b[1] - py))
            x1, y1 = int(min(w, b[2] + px)), int(min(h, b[3] + py))
            m[y0:y1, x0:x1] = True
        frames.append(fr)
        masks.append(m)
    cap.release()
    frames, masks = np.stack(frames), np.stack(masks)
    wall, never = masked_median(frames, masks)
    # 카메라가 움직였으면 프레임마다 결과와 많이 다르다 (가린 곳 빼고, 작게 줄여서 비교)
    sm = lambda a: cv2.resize(a, (320, int(320 * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA)  # noqa: E731
    g_wall = cv2.cvtColor(sm(wall), cv2.COLOR_BGR2GRAY).astype(np.float32)
    diffs = []
    for fr, m in zip(frames, masks):
        g = cv2.cvtColor(sm(fr), cv2.COLOR_BGR2GRAY).astype(np.float32)
        keep = sm(m.astype(np.uint8)) == 0
        if keep.mean() > 0.2:
            diffs.append(float(np.abs(g - g_wall)[keep].mean()))
    left = det(wall)
    left = 0 if left is None else len(left)
    return wall, dict(frames=len(frames), never=round(never, 4), persons_left=left,
                      diff_med=round(float(np.median(diffs)), 1) if diffs else np.nan,
                      diff_p90=round(float(np.percentile(diffs, 90)), 1) if diffs else np.nan)


def main(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(ROOT / "doljabi_label_result_split.csv")
    names = sorted(split[~split.split.str.startswith("안씀")].file_name.unique())
    if only:
        names = [nm for nm in names if nm in only]
    det, _ = load_rtm("cuda")
    t_start = time.time()
    for i, name in enumerate(names, 1):
        out_f = OUT / (Path(name).stem + ".jpg")
        if out_f.exists():
            continue
        t0 = time.time()
        wall, info = make(name, det)
        cv2.imencode(".jpg", wall, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(out_f))
        row = dict(file=name, width=wall.shape[1], height=wall.shape[0], **info, sec=round(time.time() - t0, 1))
        log = OUT / "wall_log.csv"
        pd.DataFrame([row]).to_csv(log, mode="a", index=False, encoding="utf-8-sig", header=not log.exists())
        print(f"[{i}/{len(names)}] {name} {row['sec']}s, total {(time.time() - t_start) / 60:.1f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
