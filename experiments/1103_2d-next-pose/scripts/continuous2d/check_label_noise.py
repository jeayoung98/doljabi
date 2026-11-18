"""10단계 '⚠️ 오래 틀린 구간 다시 보기' 2·3번 (11/05)

2. 정면 검증 창 중 MLP 오차가 가장 큰 1%: 겹치는 창은 한 장면으로 묶고(같은 조각에서 입력 끝이 30장 안), 장면을 무작위로 골라
   정답 장(가장 크게 틀린 시점)에 RTMW 정답 뼈대(파랑=왼쪽, 빨강=오른쪽)와 MLP 예측 뼈대(흰색)를 겹쳐 그림.
   가장 크게 틀린 관절은 노란 동그라미. 정답 뼈대가 몸과 안 맞으면 '정답 틀림', 맞는데 흰 뼈대만 다르면 '모델이 못 맞힘'
3. 부위별 MLP 오차와 그대로 복사 오차를, 사람 정답으로 잰 RTMW 오차(7단계 관절 시트 검증용)와 나란히

창 오차 = 몸 17점 MPJPE, 15·30장 뒤(주 점수) 중 쓸 수 있는 정답 평균
결과: out/train10/check_label_<모델>/ 장면그림_XX.jpg, 장면목록.csv, 부위별.txt
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\check_label_noise.py mlp_mse
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_review import BONES, LEFT, VIDEO_DIR  # noqa: E402
from window_data import OFFSETS, make_window  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T10 = ROOT / "out" / "train10"
PART = {"머리": [0], "몸통": [1, 2, 7, 8], "팔": [3, 4, 5, 6], "손": list(range(17, 23)), "다리": [9, 10, 11, 12],
        "발": [13, 14, 15, 16]}
N_SHOW, TILE = 36, 400


def window_err(pred, tgt, mask):
    e = np.linalg.norm(pred - tgt, axis=-1)[:, :, :17].mean(2)
    m = mask[:, [2, 3]]
    s = (e[:, [2, 3]] * m).sum(1) / np.maximum(m.sum(1), 1)
    s[m.sum(1) == 0] = np.nan
    return s, e


def scenes(top, run, e):
    """오차 큰 창을 장면으로 묶기: 같은 조각에서 입력 끝이 30장 안이면 한 장면. 장면마다 오차 가장 큰 창"""
    order = np.lexsort((e[top], run[top]))
    t = top[order]
    groups, cur = [], [t[0]]
    for a, b in zip(t[:-1], t[1:]):
        if run[b] == run[a] and e[b] - e[a] <= 30:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    return groups


def draw_skel(img, k, color=None, thick=2):
    for a, c in BONES:
        if color is None:
            col = (255, 120, 0) if (a in LEFT and c in LEFT) else (0, 0, 255) if (a not in LEFT and c not in LEFT) else (0, 220, 0)
        else:
            col = color
        cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[c, 0]), int(k[c, 1])), col, thick)


def tile(stem, name, frame, tk, pk, worst, label):
    cap = cv2.VideoCapture(str(VIDEO_DIR / name))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok, img = cap.read()
    cap.release()
    if not ok:
        return np.zeros((TILE, TILE, 3), np.uint8)
    both = np.concatenate([tk, pk])
    x0, y0 = both.min(0)
    x1, y1 = both.max(0)
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, 0.65 * max(x1 - x0, y1 - y0, 80)
    thick = max(2, int(s / 120))
    draw_skel(img, pk, (255, 255, 255), thick)
    draw_skel(img, tk, None, thick)
    cv2.circle(img, (int(tk[worst, 0]), int(tk[worst, 1])), thick * 4, (0, 255, 255), thick)
    H, W = img.shape[:2]
    a, b = int(max(0, cy - s)), int(min(H, cy + s))
    c, d = int(max(0, cx - s)), int(min(W, cx + s))
    crop = cv2.resize(img[a:b, c:d], (TILE, TILE))
    cv2.rectangle(crop, (0, 0), (TILE, 26), (0, 0, 0), -1)
    cv2.putText(crop, label, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return crop


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "mlp_mse"
    out = T10 / f"check_label_{model}"
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(T10 / "front_trainval.npz")
    pred = np.load(T10 / model / "oof_pred.npz")["pred"]
    tgt, mask, run, e, vid, vids = d["target"], d["mask"], d["run"], d["e"], d["vid"], d["vids"]
    s, herr = window_err(pred, tgt, mask)
    ok = np.isfinite(s)
    cut = np.nanquantile(s, 0.99)
    top = np.flatnonzero(ok & (s >= cut))
    groups = scenes(top, run, e)
    reps = [g[int(np.argmax(s[g]))] for g in groups]
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(reps, min(N_SHOW, len(reps)), replace=False), key=lambda i: -s[i])
    F = np.load(ROOT / "out" / "windows" / "frames.npz")
    kp, frame = F["kp"], F["frame"]
    sp = pd.read_csv(ROOT / "doljabi_label_result_split.csv")
    names = {Path(n).stem: n for n in sp.file_name.unique()}
    rows, tiles = [], []
    for n, i in enumerate(pick, 1):
        _, _, _, origin, torso = make_window(kp, int(e[i]))
        hs = [h for h in (2, 3) if mask[i, h]]
        h = max(hs, key=lambda h: herr[i, h])
        k = OFFSETS[h]
        tk = tgt[i, h] * torso + origin
        pk = pred[i, h] * torso + origin
        je = np.linalg.norm(pred[i, h] - tgt[i, h], axis=-1)
        worst = int(np.argmax(je[:17]))
        stem = str(vids[vid[i]])
        f_t = int(frame[e[i] + k])
        tiles.append(tile(stem, names[stem], f_t, tk[:23], pk[:23], worst, f"{n:02d} {stem[:18]} f{f_t} +{k} err {s[i]:.2f}"))
        rows.append(dict(번호=n, 영상=stem, 정답_frame=f_t, 입력끝_frame=int(frame[e[i]]), 시점_장=k, 창오차=round(float(s[i]), 3),
                         가장_틀린_관절=worst, 장면_창수=len(next(g for g in groups if i in g)), 판정=""))
    for p in range(0, len(tiles), 6):
        sheet = tiles[p:p + 6] + [np.zeros_like(tiles[0])] * (6 - len(tiles[p:p + 6]))
        img = np.vstack([np.hstack(sheet[:3]), np.hstack(sheet[3:])])
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(out / f"장면그림_{p // 6 + 1:02d}.jpg"))
    pd.DataFrame(rows).to_csv(out / "장면목록.csv", index=False, encoding="utf-8-sig")
    # 3. 부위별
    txt = (ROOT / "out" / "pose_fix_v2" / "채점_검증용.txt").read_text(encoding="utf-8")
    sheet = {m.group(1): (float(m.group(3)), float(m.group(2))) for m in
             re.finditer(r"^(몸통|머리|팔|손|다리|발)\s+점\s+\d+\s+고침\s+[\d.]+%\s+크게 틀림\s+([\d.]+)%.*?평균 오차 ([\d.]+)", txt, re.M)}
    be = np.load(T10 / "baseline_err.npz")["copy"]
    me = np.linalg.norm(pred - tgt, axis=-1)
    lines = [f"모델 {model}. 오차 큰 1% 기준 창 오차 {cut:.3f} 이상 {len(top)}개 → 장면 {len(groups)}개, 그림 {len(pick)}개",
             "부위별 MPJPE (몸통 길이 단위, 검증 조각 5개 합쳐서). 맨 오른쪽 = 사람 정답으로 잰 RTMW 오차 (관절 시트 검증용 20장, 평균 / 0.3배 넘게 틀린 비율, 최소치)",
             f"{'부위':4s} {'복사 15장':>9s} {'복사 30장':>9s} {'MLP 3장':>8s} {'MLP 8장':>8s} {'MLP 15장':>9s} {'MLP 30장':>9s}   정답 자체 오차"]
    for part, j in PART.items():
        row = []
        for err, hs in [(be, (2, 3)), (me, (0, 1, 2, 3))]:
            for h in hs:
                row.append(err[:, h, :][:, j].mean(1)[mask[:, h]].mean())
        lab = sheet.get(part)
        lines.append(f"{part:4s} " + " ".join(f"{v:9.3f}" for v in row) + (f"   {lab[0]:.2f} / {lab[1]:.1f}%" if lab else ""))
    (out / "부위별.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
