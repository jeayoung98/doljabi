"""포즈 모델 비교 ②: 샘플 영상 20개에서 정답 없이 세는 지표.

- 학습검증 쪽 성공 영상(들고찍음·측면 메모 빼고)에서 20개를 고른다. 평가 A·B 영상은 쓰지 않는다
- 영상마다 가장 긴 동작 구간의 가운데 10초를 초당 약 30장으로
- 사람 찾기(YOLOX)는 세 모델이 같이 쓴다. MediaPipe는 그 상자들을 합친 고정 크롭에 돌린다 (예전 실험과 같은 방식)
"""
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pose_common import IDX, ROOT, best_box_by_score, draw, iou, load_rtm, mp_landmarker, mp_run, wb_to_ours  # noqa: E402

VIDEO_DIR = Path(r"H:\내 드라이브\돌잡이_영상\03_작업완료")
OUT = ROOT / "out" / "pose_compare"
IMG = OUT / "images"
IMG.mkdir(parents=True, exist_ok=True)
N_VIDEOS, WIN_S, SEED = 20, 10.0, 7
MODELS = ["MediaPipe", "RTMW-l", "DWPose-l"]
COLORS = {"MediaPipe": (255, 160, 0), "RTMW-l": (0, 200, 0), "DWPose-l": (200, 0, 200)}


def gkey(name):
    m = re.match(r"Copy of (\d{2})", name)
    if m:
        return "문제" + m.group(1)
    m = re.search(r"(\d{8})_\d{6}", name)
    if m:
        return m.group(1)
    m = re.match(r"IMG_(\d+)", name, re.I)
    if m:
        return f"IMG{int(m.group(1)) // 50}"
    return re.sub(r"\d+(\(\d\))?\.\w+$", "", name)


def choose(split_csv):
    d = pd.read_csv(split_csv)
    v = d.groupby("file_name").agg(split=("split", "first"), verdict=("verdict", "first"), handheld=("handheld", "first"),
                                   worker=("worker", "first"), fps=("fps", "first"),
                                   note=("note", lambda s: " ".join(s.dropna().astype(str)))).reset_index()
    mv = d[d.seg_type == "move"].copy()
    mv["sec"] = mv.n_frames / mv.fps
    longest = mv.sort_values("sec").groupby("file_name").tail(1).set_index("file_name")
    v = v[v.split.str.startswith("학습검증") & (v.verdict == "success") & ~v.handheld & ~v.note.str.contains("측면")]
    v = v[v.file_name.isin(longest.index[longest.sec >= 6])]
    rnd = random.Random(SEED)
    rows = v.sample(frac=1, random_state=SEED).to_dict("records")
    picked, per_group, per_worker = [], {}, {}
    # 라벨러마다 최소 2개씩 먼저, 그다음 나머지. 같은 그룹은 2개까지
    for need_worker in [True, False]:
        for r in rows:
            if len(picked) >= N_VIDEOS or r in picked:
                continue
            g = gkey(r["file_name"])
            if per_group.get(g, 0) >= 2:
                continue
            if need_worker and per_worker.get(r["worker"], 0) >= 2:
                continue
            picked.append(r)
            per_group[g] = per_group.get(g, 0) + 1
            per_worker[r["worker"]] = per_worker.get(r["worker"], 0) + 1
    rnd.shuffle(picked)
    out = []
    for r in picked:
        s = longest.loc[r["file_name"]]
        mid = (s.start_frame + s.end_frame) / 2
        half = WIN_S * s.fps / 2
        a, b = int(max(s.start_frame, mid - half)), int(min(s.end_frame, mid + half))
        out.append(dict(file=r["file_name"], worker=r["worker"], fps=float(r["fps"]), a=a, b=b))
    return out


def run_video(item, det, poses):
    path = str(VIDEO_DIR / item["file"])
    step = max(1, round(item["fps"] / 30))
    frames_idx = list(range(item["a"], item["b"] + 1, step))
    # 1차: 사람 상자
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, item["a"])
    boxes, prev, i, size = {}, None, item["a"], None
    t_det = []
    while i <= item["b"]:
        ok, fr = cap.read()
        if not ok:
            break
        if i in frames_idx:
            size = fr.shape
            t0 = time.time()
            cands = det(fr)
            t_det.append(time.time() - t0)
            bx = None
            if cands is not None and len(cands):
                if prev is not None:
                    # 앞 프레임 상자와 가장 많이 겹치는 상자. 겹침이 적으면(사람을 놓침) 점수로 다시 고른다
                    ov = [iou(prev, c) for c in cands]
                    k = int(np.argmax(ov))
                    bx = cands[k] if ov[k] >= 0.3 else None
                if bx is None:
                    bx, _ = best_box_by_score(fr, cands, poses["RTMW-l"])
            if bx is not None:
                boxes[i] = bx
                prev = bx
        i += 1
    cap.release()
    if not boxes:
        return None
    allb = np.array(list(boxes.values()))
    x0, y0, x1, y1 = allb[:, 0].min(), allb[:, 1].min(), allb[:, 2].max(), allb[:, 3].max()
    mx, my = (x1 - x0) * 0.15, (y1 - y0) * 0.15
    H, W = size[:2]
    crop = (int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my)))
    # 2차: 세 모델
    res = {m: [] for m in MODELS}
    times = {m: [] for m in MODELS}
    kept = []
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, item["a"])
    i, ts_ms, prev_hip = item["a"], 0, None
    best = (-1, None)
    with mp_landmarker() as lm:
        while i <= item["b"]:
            ok, fr = cap.read()
            if not ok:
                break
            if i in frames_idx:
                ts_ms += 1000.0 * step / item["fps"]
                cur = {}
                t0 = time.time()
                p = mp_run(lm, fr, crop, ts_ms, prev_hip)
                times["MediaPipe"].append(time.time() - t0)
                cur["MediaPipe"] = p if p is not None else np.full((23, 3), np.nan)
                if p is not None:
                    prev_hip = np.nanmean(p[[IDX[23], IDX[24]], :2], axis=0)
                bx = boxes.get(i)
                for name, pm in poses.items():
                    if bx is None:
                        cur[name] = np.full((23, 3), np.nan)
                        continue
                    t0 = time.time()
                    kp, sc = pm(fr, bboxes=[bx])
                    times[name].append(time.time() - t0)
                    cur[name] = wb_to_ours(kp[0], sc[0])
                for m in MODELS:
                    res[m].append(cur[m])
                kept.append(i)
                # 손·발 점에서 모델끼리 가장 크게 갈리는 프레임을 그림으로 남긴다
                # 세 모델이 다 사람을 잡은 프레임에서만 고른다 (한쪽이 비면 비교가 안 됨)
                ids = [IDX[k] for k in (17, 18, 19, 20, 21, 22, 29, 30, 31, 32)]
                valid = all(np.isfinite(cur[m][ids, :2]).all() for m in MODELS)
                dis = sum(np.linalg.norm(cur[a][ids, :2] - cur[b][ids, :2], axis=1).sum()
                          for a, b in [("MediaPipe", "RTMW-l"), ("MediaPipe", "DWPose-l"), ("RTMW-l", "DWPose-l")]) if valid else -1
                if bx is not None and valid and dis > best[0]:
                    best = (dis, (fr.copy(), {m: cur[m].copy() for m in MODELS}, bx, i))
            i += 1
    cap.release()
    if best[1] is not None:
        fr, cur, bx, fi = best[1]
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        cx0, cy0 = int(max(0, bx[0] - 0.2 * bw)), int(max(0, bx[1] - 0.2 * bh))
        cx1, cy1 = int(min(W, bx[2] + 0.2 * bw)), int(min(H, bx[3] + 0.2 * bh))
        panels = []
        for m in MODELS:
            im = draw(fr.copy(), cur[m], COLORS[m], 2)[cy0:cy1, cx0:cx1]
            scale = 480 / im.shape[0]
            im = cv2.resize(im, (int(im.shape[1] * scale), 480))
            cv2.putText(im, m, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
            cv2.putText(im, m, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[m], 2)
            panels.append(im)
        stem = re.sub(r"[^\w.-]", "_", Path(item["file"]).stem)
        cv2.imencode(".png", np.hstack(panels))[1].tofile(str(IMG / f"{stem}_f{fi}.png"))
    arr = {m: np.array(res[m]) for m in MODELS}
    return arr, {m: float(np.mean(times[m]) * 1000) if times[m] else np.nan for m in MODELS}, float(np.mean(t_det) * 1000), len(kept)


def metrics(a):
    """a: (T, 23, 3) → 지표. 길이 단위는 몸통 길이."""
    xy = a[:, :, :2]
    sh = xy[:, [IDX[11], IDX[12]]].mean(axis=1)
    hp = xy[:, [IDX[23], IDX[24]]].mean(axis=1)
    torso = np.linalg.norm(sh - hp, axis=1)
    Tm = np.nanmedian(torso)
    n = len(a)
    miss = np.isnan(xy[:, IDX[23], 0]) | (np.nanmean(a[:, [IDX[k] for k in (11, 12, 23, 24, 25, 26)], 2], axis=1) < 0.3)
    # 좌우 뒤바뀜
    lr = 0
    for l, r in [(13, 14), (15, 16), (25, 26), (27, 28)]:
        L, R = xy[:, IDX[l]], xy[:, IDX[r]]
        same = np.linalg.norm(L[1:] - L[:-1], axis=1) + np.linalg.norm(R[1:] - R[:-1], axis=1)
        swap = np.linalg.norm(L[1:] - R[:-1], axis=1) + np.linalg.norm(R[1:] - L[:-1], axis=1)
        lr += int(np.nansum((swap < 0.5 * same) & (same > 0.4 * Tm)))
    # 손 삼각형(엄지·검지·새끼) 방향이 한 프레임 뒤집혔다가 3프레임 안에 돌아옴
    # 세 점이 거의 한 줄이면(사이각 sin < 0.3) 작은 흔들림에도 부호가 바뀌어서 세지 않는다
    hand = 0
    for th, ix, pk in [(21, 19, 17), (22, 20, 18)]:
        T_, I_, P_ = xy[:, IDX[th]], xy[:, IDX[ix]], xy[:, IDX[pk]]
        v1, v2 = I_ - T_, P_ - T_
        cr = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        sin = cr / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
        big = (np.abs(sin) > 0.3) & (np.linalg.norm(v1, axis=1) > 0.05 * Tm) & (np.linalg.norm(v2, axis=1) > 0.05 * Tm)
        s = np.where(big, np.sign(cr), 0)
        for t in range(1, n - 1):
            if s[t] != 0 and s[t - 1] != 0 and s[t] != s[t - 1]:
                if any(s[t + k] == s[t - 1] for k in range(1, 4) if t + k < n):
                    hand += 1
    # 발(뒤꿈치→발끝) 방향이 한 프레임에 120도 넘게 돌았다가 돌아옴
    # 뒤에서 보면 뒤꿈치와 발끝이 겹쳐 짧아지는데, 그럴 땐 방향이 의미 없어서 길이가 몸통 0.12배 넘을 때만 센다
    foot = 0
    for he, to in [(29, 31), (30, 32)]:
        v = xy[:, IDX[to]] - xy[:, IDX[he]]
        ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        long_ = np.linalg.norm(v, axis=1) > 0.12 * Tm
        def dif(a1, a2):
            return np.abs((a1 - a2 + 180) % 360 - 180)
        for t in range(1, n - 1):
            if long_[t] and long_[t - 1] and dif(ang[t], ang[t - 1]) > 120:
                if any(dif(ang[t + k], ang[t - 1]) < 60 for k in range(1, 4) if t + k < n):
                    foot += 1
    # 흔들림: 2차 차분 / 몸통 길이 (%)
    core = [IDX[k] for k in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)]
    acc = np.linalg.norm(xy[2:, core] - 2 * xy[1:-1, core] + xy[:-2, core], axis=2) / Tm * 100
    jitter = float(np.nanmedian(acc))
    # 7단계 자동 규칙에 걸리는 프레임 (몸통 길이 40% 벗어남, 골반이 한 프레임에 몸통 0.5배 넘게 튐)
    jump = np.r_[False, np.linalg.norm(hp[1:] - hp[:-1], axis=1) > 0.5 * Tm]
    drop = (np.abs(torso - Tm) > 0.4 * Tm) | jump | miss
    per_k = 1000 / max(n, 1)
    return dict(frames=n, miss_pct=miss.mean() * 100, lr_per1k=lr * per_k, hand_flick_per1k=hand * per_k,
                foot_flick_per1k=foot * per_k, jitter_pct=jitter, drop_pct=drop.mean() * 100)


def main():
    items = choose(ROOT / "doljabi_label_result_split.csv")
    pd.DataFrame(items).to_csv(OUT / "sample_videos.csv", index=False, encoding="utf-8-sig")
    det, poses = load_rtm("cuda")
    rows = []
    for k, it in enumerate(items, 1):
        print(f"[{k}/{len(items)}] video", flush=True)
        done_npz = OUT / f"sample_{k:02d}.npz"
        if done_npz.exists():  # 중간에 끊겼다가 다시 돌릴 때: 끝난 영상은 저장된 좌표로 지표만 계산
            z = np.load(done_npz)
            for m in MODELS:
                row = dict(file=it["file"], worker=it["worker"], model=m, ms_per_frame=np.nan, det_ms=np.nan)
                row.update(metrics(z[m]))
                rows.append(row)
            continue
        r = run_video(it, det, poses)
        if r is None:
            rows.append(dict(file=it["file"], model="(사람 못 찾음)"))
            continue
        arr, ms, det_ms, nf = r
        np.savez_compressed(OUT / f"sample_{k:02d}.npz", **{m: arr[m] for m in MODELS})
        for m in MODELS:
            row = dict(file=it["file"], worker=it["worker"], model=m, ms_per_frame=ms[m], det_ms=det_ms)
            row.update(metrics(arr[m]))
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "sample_metrics.csv", index=False, encoding="utf-8-sig")
    cols = ["miss_pct", "lr_per1k", "hand_flick_per1k", "foot_flick_per1k", "jitter_pct", "drop_pct", "ms_per_frame"]
    S = R.groupby("model")[cols].mean().round(2)
    W = R.groupby("model")[["lr_per1k", "hand_flick_per1k", "foot_flick_per1k"]].median().round(2)
    lines = [f"영상 {R.file.nunique()}개, 모델별 프레임 합 {int(R.groupby('model').frames.sum().iloc[0])}",
             f"사람 찾기(YOLOX) 평균 {R.det_ms.mean():.1f} ms/프레임", "", "== 평균 (영상별 값의 평균)", S.to_string(), "",
             "== 중앙값 (뒤바뀜 지표)", W.to_string()]
    (OUT / "sample_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
