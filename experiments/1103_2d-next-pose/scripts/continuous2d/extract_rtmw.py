"""6단계: RTMW-l로 전체 영상 관절 뽑기 (133점 전부 저장).

영상마다
- 나눔표 CSV에서 split이 '안씀'이 아닌 영상만. 구간(동작·탑·실패)을 합치고, 30초 이하 빈틈은 메워서 조각(piece)으로 만든다
- 초당 약 30장 (60fps는 한 장 걸러)
- 1차: 10장마다 사람 찾기(상자만 저장). 그중 1초에 한 번은 관절로 앞·뒷모습도 본다 → 사람 줄(track) 만들기 → 등반자 고르기
    후보 = 뒷모습(왼쪽 어깨가 화면 왼쪽)이 60% 넘는 사람. 그중 조각 동안 위로 가장 많이 올라간 사람
    화면 옆 가장자리에 잘린 사람은 다른 후보가 있으면 뺀다 (v2)
    뒷모습 후보 둘이 같이 올라가면 '헷갈림'으로 남기고 그 조각은 뽑지 않는다 (사람에게 묻는다)
- 따라가기: 10장마다 찾은 상자 중 등반자 상자를 고른다. 1초마다의 사람 줄 상자를 길잡이로 쓰고 (v2),
  놓치면 찾는 범위를 넓히고 (v2), 사람 줄이 조각 중간부터 시작하면 그 앞은 거꾸로 따라간다 (v2)
- 2차: 사이 프레임은 상자를 이어 그린 뒤 RTMW-l을 묶어서 돌린다
- 결과: out/pose_rtmw/<영상>.npz (frame, msec, kps(N,133,2), scores(N,133), boxes(N,4), piece)
  이미 있는 영상은 건너뛴다 (중간에 끊겨도 이어서 돌릴 수 있음)
- v2 (11/04): 첫 전체 뽑기에서 틀린 조각 약 15개의 원인 세 가지(가장자리 사람 고름, 놓치면 못 찾음, 앞부분 빈 곳)를 고침
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pose_common import POSE_URLS, ROOT, iou, load_rtm  # noqa: E402
from rtmlib.tools.pose_estimation.post_processings import get_simcc_maximum  # noqa: E402

VIDEO_DIR = Path(r"H:\내 드라이브\돌잡이_영상\03_작업완료")
OUT = ROOT / "out" / "pose_rtmw"
OUT.mkdir(parents=True, exist_ok=True)
GAP_FILL_S = 30      # 이 이하 빈틈은 메워서 한 조각으로 (확인목록의 빈 구간까지 뽑으려고)
SCAN_EVERY_S = 1.0   # 1차 사람 찾기 간격
DET_EVERY = 10       # 2차 사람 찾기 간격 (30fps 기준 프레임)
BATCH = 32
L_SH, R_SH = 5, 6    # COCO 왼어깨·오른어깨
CODE_VERSION = "extract_rtmw v2 (11/04)"  # v1 파일에는 이 값이 없음
SMALL_LOST = 0.3     # 사람 찾기를 놓친 비율이 이보다 크면 '작은 사람 모드'로 다시 찾아 본다 (v2)
# 규칙으로 안 갈려서 그림을 보고 등반자 위치(화면 가로 비율)를 정해 준 조각 (v2)
PICK_HINT = {
    ("IMG_7425.MOV", 0): 0.63,  # 11/04 확인: 등반자는 가운데, 오른쪽 끝 사람은 옆 벽에서 더 많이 올라감
    # 11/04 8단계에서 '헷갈림'으로 안 뽑힌 걸 발견, 그림 6장으로 등반자가 처음부터 끝까지 한 사람인 것 확인
    ("20250727_164122.mp4", 0): 0.40,  # 검은 티·카키 바지 등반자 (가로 0.25~0.65를 오감). 왼쪽 끝은 옆 벽 사람
    ("IMG_7069.MOV", 0): 0.42,  # 멀리 작게 찍힌 한 사람이 상자 둘로 잡힘
}


def pieces_of(g, fps):
    """라벨 구간은 0.5초 안으로 붙어 있으면 한 조각('seg'). 그 사이 30초 이하 빈틈은 따로 된 조각('gap')으로
    (확인목록에서 '올라감'이 나오면 쓰려고). 조각마다 등반자를 따로 다시 고른다"""
    s = g[g.seg_type.notna()].sort_values("start_frame")
    segs = []
    for a, b in zip(s.start_frame.astype(int), s.end_frame.astype(int)):
        if segs and a - segs[-1][1] <= 0.5 * fps:
            segs[-1][1] = max(segs[-1][1], b)
        else:
            segs.append([a, b])
    out = []
    for k, (a, b) in enumerate(segs):
        if k and 0.5 * fps < a - segs[k - 1][1] <= GAP_FILL_S * fps:
            out.append([segs[k - 1][1] + 1, a - 1, "gap"])
        out.append([a, b, "seg"])
    return out


class Pose:
    """RTMPose 모델을 여러 상자 한 번에 돌리기 (rtmlib 전처리·후처리 그대로)"""

    def __init__(self, model):
        self.m = model

    def __call__(self, frames_boxes):
        if not frames_boxes:
            return np.zeros((0, 133, 2)), np.zeros((0, 133))
        imgs, cs = [], []
        for fr, bx in frames_boxes:
            img, c, s = self.m.preprocess(fr, bx)
            imgs.append(img.transpose(2, 0, 1))
            cs.append((c, s))
        kps, scs = [], []
        sess = self.m.session
        name_in = sess.get_inputs()[0].name
        names_out = [o.name for o in sess.get_outputs()]
        for i in range(0, len(imgs), BATCH):
            x = np.ascontiguousarray(np.stack(imgs[i:i + BATCH]), dtype=np.float32)
            sx, sy = sess.run(names_out, {name_in: x})
            locs, sc = get_simcc_maximum(sx, sy)
            for j in range(len(locs)):
                c, s = cs[i + j]
                k = locs[j] / 2.0 / self.m.model_input_size * s + c - s / 2
                kps.append(k)
                scs.append(sc[j])
        return np.array(kps), np.array(scs)


def open_video(path):
    # 하드웨어 풀기는 아이폰 4K(HEVC)에서 실패해서 일반 방식으로 (11/03 확인)
    return cv2.VideoCapture(str(path))


def inside(b, k):
    """상자 b가 상자 k 안에 들어간 비율"""
    w = max(0.0, min(b[2], k[2]) - max(b[0], k[0]))
    h = max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
    return w * h / max((b[2] - b[0]) * (b[3] - b[1]), 1)


def det_small(det, fr):
    """작게·어둡게 찍힌 사람용 (v2): 기준 점수를 0.7→0.4로 낮추고,
    화면 전체 + 겹치게 자른 4조각(각 가로·세로 60%)에서 찾은 상자를 합친다. 이미 찾은 상자 안에 70% 넘게 들어가는 건 버림"""
    keep_thr = det.score_thr
    det.score_thr = 0.4
    try:
        bs = det(fr)
        out = [] if bs is None else [np.array(b, float) for b in bs]
        h, w = fr.shape[:2]
        tw, th = int(0.6 * w), int(0.6 * h)
        for x0 in (0, w - tw):
            for y0 in (0, h - th):
                bs = det(np.ascontiguousarray(fr[y0:y0 + th, x0:x0 + tw]))
                for b in [] if bs is None else bs:
                    b = np.array(b, float) + [x0, y0, x0, y0]
                    if all(inside(b, k) < 0.7 for k in out):
                        out.append(b)
    finally:
        det.score_thr = keep_thr
    return out


def scan(path, piece, step, fps, det, pose, small=False):
    """1차: 10장마다 사람 찾기(상자 저장) + 그중 1초마다는 상자마다 관절로 앞·뒷모습 확인"""
    a, b = piece[:2]
    det_every = DET_EVERY * step
    k_scan = max(1, int(round(SCAN_EVERY_S * fps / det_every)))  # 사람 찾기 몇 번에 한 번 앞·뒷모습을 보나
    cap = open_video(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)  # 건너뛰어 읽어도 프레임이 정확함 (11/03 확인)
    i, samples, cands, width = a, [], {}, None
    while i <= b:
        if (i - a) % det_every == 0:
            ok, fr = cap.read()
            if not ok:
                break
            width = fr.shape[1]
            boxes = det_small(det, fr) if small else det(fr)
            boxes = [] if boxes is None else [np.array(bx, float) for bx in boxes]
            cands[i] = boxes
            if ((i - a) // det_every) % k_scan == 0:
                info = []
                if boxes:
                    kp, sc = pose([(fr, bx) for bx in boxes])
                    for bx, k, s in zip(boxes, kp, sc):
                        back = bool(k[L_SH, 0] < k[R_SH, 0])
                        info.append(dict(box=bx, back=back, score=float(s[5:17].mean())))
                samples.append((i, info))
        else:
            if not cap.grab():
                break
        i += 1
    cap.release()
    return samples, cands, width


def build_tracks(samples):
    tracks = []  # dict(items=[(frame, info)])
    for f, infos in samples:
        used = set()
        for t in tracks:
            last_f, last = t["items"][-1]
            if f - last_f > 3 * (samples[1][0] - samples[0][0] if len(samples) > 1 else 1):
                continue
            lb = last["box"]
            h = lb[3] - lb[1]
            best, bd = None, 1e9
            for k, inf in enumerate(infos):
                if k in used:
                    continue
                c1 = np.array([(lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2])
                c2 = np.array([(inf["box"][0] + inf["box"][2]) / 2, (inf["box"][1] + inf["box"][3]) / 2])
                d = np.linalg.norm(c1 - c2)
                if d < 0.6 * h and d < bd:
                    best, bd = k, d
            if best is not None:
                t["items"].append((f, infos[best]))
                used.add(best)
        for k, inf in enumerate(infos):
            if k not in used and inf["score"] > 0.2:
                tracks.append(dict(items=[(f, inf)]))
    return tracks


def choose(tracks, n_samples, width, hint=None):
    cands = []
    for t in tracks:
        items = t["items"]
        cov = len(items) / max(n_samples, 1)
        back = np.mean([inf["back"] for _, inf in items])
        score = np.mean([inf["score"] for _, inf in items])
        cy = np.array([(inf["box"][1] + inf["box"][3]) / 2 for _, inf in items])
        hh = np.median([inf["box"][3] - inf["box"][1] for _, inf in items])
        k0 = max(1, len(cy) // 5)
        rise = float(np.median(cy[:k0]) - cy.min())  # 올라간 픽셀
        edge = float(np.mean([inf["box"][0] < 0.01 * width or inf["box"][2] > 0.99 * width for _, inf in items]))
        frames = [f for f, _ in items]
        cx = float(np.median([(inf["box"][0] + inf["box"][2]) / 2 for _, inf in items]))
        cands.append(dict(t=t, cov=cov, back=back, score=score, rise=rise, hh=hh, edge=edge, cx=cx, f0=min(frames), f1=max(frames)))
    good = [c for c in cands if c["cov"] >= 0.3 and c["back"] >= 0.6 and c["score"] > 0.3]
    # 화면 옆 가장자리에 잘린 사람은 다른 후보가 있으면 뺀다 (v2)
    inner = [c for c in good if c["edge"] < 0.5]
    if inner:
        good = inner
    # 올라간 정도 = 올라간 픽셀 ÷ 키. 작게 잡힌 사람(멀리 있거나 잘린 사람)이 유리하지 않게, 키는 후보들의 가운데 값보다 작게 잡지 않는다 (v2)
    h_ref = float(np.median([c["hh"] for c in good])) if good else 0.0
    for c in cands:
        h = max(c["hh"], h_ref)
        c["travel"] = c["rise"] / h if h > 0 else 0.0
    if hint is not None and good:
        return min(good, key=lambda c: abs(c["cx"] - hint * width)), "그림 보고 지정", good
    if not good:
        pool = [c for c in cands if c["cov"] >= 0.3] or cands
        if not pool:
            return None, "사람 없음", cands
        best = max(pool, key=lambda c: c["cov"] * c["score"])
        return best, "뒷모습 후보 없음", cands
    good.sort(key=lambda c: -c["travel"])
    if len(good) >= 2 and good[1]["travel"] >= 0.5:
        a, b = good[0], good[1]
        overlap = (min(a["f1"], b["f1"]) - max(a["f0"], b["f0"])) / max(1, min(a["f1"] - a["f0"], b["f1"] - b["f0"]))
        if overlap >= 0.5:
            return None, "헷갈림: 뒷모습 둘이 같이 올라감", good
    return good[0], "", good


def match(ref, boxes, miss):
    """기준 상자와 이어지는 상자 고르기. 놓친 횟수(miss)만큼 찾는 범위를 넓힌다 (v2)"""
    ra = (ref[2] - ref[0]) * (ref[3] - ref[1])
    # 카메라 앞을 지나가는 사람처럼 크기가 확 다른 상자는 등반자가 아님
    boxes = [c for c in boxes if 0.4 <= (c[2] - c[0]) * (c[3] - c[1]) / max(ra, 1) <= 2.5]
    if not boxes:
        return None
    ov = [iou(ref, c) for c in boxes]
    k = int(np.argmax(ov))
    if ov[k] >= 0.2:
        return boxes[k]
    # 크게 움직였으면 중심 거리로
    c0 = np.array([(ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2])
    d = [np.linalg.norm(c0 - np.array([(c[0] + c[2]) / 2, (c[1] + c[3]) / 2])) for c in boxes]
    k = int(np.argmin(d))
    return boxes[k] if d[k] < min(0.6 * (1 + miss), 2.0) * (ref[3] - ref[1]) else None


def follow(cands, track):
    """10장마다 찾은 상자들 중 등반자 상자 고르기 → {지점: 상자}, {지점: 놓침}
    - 1차에서 고른 사람 줄(1초마다 상자)이 있는 시간에는 그 상자를 이어 그린 것을 기준으로 삼는다 (v2: 한 번 놓쳐도 다음 1초에 다시 찾음)
    - 사람 줄 밖에서는 바로 옆 지점의 상자를 기준으로
    - 사람 줄의 첫 지점에서 앞으로 따라가고, 그 앞(조각 처음 ~ 사람 줄 시작)은 거꾸로 따라간다 (v2)"""
    tf = np.array([f for f, _ in track["t"]["items"]])
    tb = np.array([inf["box"] for _, inf in track["t"]["items"]])

    def guide(i):
        if i < tf[0] or i > tf[-1]:
            return None
        k = int(np.searchsorted(tf, i))
        if tf[k] == i:
            return tb[k]
        w = (i - tf[k - 1]) / (tf[k] - tf[k - 1])
        return (1 - w) * tb[k - 1] + w * tb[k]

    boxes, lost = {}, {}

    def walk(order):
        prev, miss = tb[0], 0
        for i in order:
            ref = guide(i)
            ref = prev if ref is None else ref
            pick = match(ref, cands[i], miss)
            lost[i] = pick is None
            miss = miss + 1 if pick is None else 0
            boxes[i] = np.array(ref if pick is None else pick, float)
            prev = boxes[i]

    pts = sorted(cands)
    walk([i for i in pts if i >= tf[0]])
    walk([i for i in reversed(pts) if i < tf[0]])
    return boxes, lost


def extract_piece(path, piece, step, pose, det_points, det_lost):
    """2차: 사람 찾기 지점 사이 프레임은 상자를 이어 그리고, 묶어서 관절 찾기"""
    a, b = piece[:2]
    wset = set(range(a, b + 1, step))
    keys = np.array(sorted(det_points))
    cap = open_video(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    frames_out, msec_out, boxes_out, lost_out, kps_all, scs_all = [], [], [], [], [], []
    jobs = []

    def run():
        k, s = pose(jobs)
        kps_all.append(k)
        scs_all.append(s)
        jobs.clear()

    i = a
    while i <= b:
        if i in wset:
            ok, fr = cap.read()
            if not ok:
                break
            k_hi = int(np.searchsorted(keys, i))
            lo = keys[max(0, k_hi - 1)] if (k_hi >= len(keys) or keys[k_hi] != i) else i
            hi = keys[min(k_hi, len(keys) - 1)]
            w = 0.0 if hi == lo else (i - lo) / (hi - lo)
            bx = (1 - w) * det_points[lo] + w * det_points[hi]
            mx, my = 0.1 * (bx[2] - bx[0]), 0.1 * (bx[3] - bx[1])
            bx = np.array([bx[0] - mx, bx[1] - my, bx[2] + mx, bx[3] + my])
            jobs.append((fr, bx))
            boxes_out.append(bx)
            frames_out.append(i)
            msec_out.append(cap.get(cv2.CAP_PROP_POS_MSEC))
            lost_out.append(bool(det_lost[lo] or det_lost[hi]))
            if len(jobs) >= 16:  # 4K 프레임을 많이 들고 있지 않게 조금씩 처리
                run()
        else:
            if not cap.grab():
                break
        i += 1
    cap.release()
    if jobs:
        run()
    k = np.concatenate(kps_all) if kps_all else np.zeros((0, 133, 2))
    s = np.concatenate(scs_all) if scs_all else np.zeros((0, 133))
    return np.array(frames_out), np.array(msec_out), k, s, np.array(boxes_out), np.array(lost_out), int(sum(det_lost.values()))


def main(only=None):
    split = pd.read_csv(ROOT / "doljabi_label_result_split.csv")
    use = split[~split.split.str.startswith("안씀")]
    det, poses = load_rtm("cuda")
    pose = Pose(poses["RTMW-l"])
    log_rows, amb_rows = [], []
    names = sorted(use.file_name.unique())
    if only:
        names = [n for n in names if n in only]
    t_start = time.time()
    for n_i, name in enumerate(names, 1):
        out_f = OUT / (Path(name).stem + ".npz")
        if out_f.exists():
            continue
        g = use[use.file_name == name]
        fps = float(g.fps.iloc[0])
        step = max(1, round(fps / 30))
        pieces = pieces_of(g, fps)
        if not pieces:
            continue
        t0 = time.time()
        res = dict(frame=[], msec=[], kps=[], scores=[], boxes=[], piece=[], lost=[])
        notes = []
        piece_info = []
        for p_i, pc in enumerate(pieces):
            piece_info.append(dict(piece=p_i, start=pc[0], end=pc[1], kind=pc[2]))
            hint = PICK_HINT.get((name, p_i))
            samples, det_cands, width = scan(VIDEO_DIR / name, pc, step, fps, det, pose)
            tracks = build_tracks(samples)
            best, flag, cands = choose(tracks, len(samples), width or 1, hint)
            if flag:
                notes.append(f"조각{p_i}:{flag}")
            if best is None:
                amb_rows.append(dict(file=name, piece=p_i, kind=pc[2], start=pc[0], end=pc[1], reason=flag,
                                     candidates=json.dumps([dict(travel=round(c["travel"], 2), back=round(float(c["back"]), 2),
                                                                 cov=round(c["cov"], 2),
                                                                 box=[int(v) for v in c["t"]["items"][0][1]["box"]])
                                                            for c in cands[:4]], ensure_ascii=False)))
                continue
            det_points, det_lost = follow(det_cands, best)
            miss = float(np.mean(list(det_lost.values())))
            if miss > SMALL_LOST:
                # 사람 찾기를 자주 놓치면 작게·어둡게 찍힌 경우가 많다 → 작은 사람 모드로 다시 찾아서 덜 놓치면 그걸 쓴다 (v2)
                s2, c2, _ = scan(VIDEO_DIR / name, pc, step, fps, det, pose, small=True)
                b2, _, _ = choose(build_tracks(s2), len(s2), width or 1, hint)
                if b2 is not None:
                    p2, l2 = follow(c2, b2)
                    miss2 = float(np.mean(list(l2.values())))
                    notes.append(f"조각{p_i}:작은 사람 모드 놓침 {miss:.2f}→{miss2:.2f}" + ("" if miss2 < miss else " (안 씀)"))
                    if miss2 < miss:
                        det_points, det_lost = p2, l2
            fr, ms, k, s, bx, lf, lost = extract_piece(VIDEO_DIR / name, pc, step, pose, det_points, det_lost)
            res["frame"].append(fr)
            res["msec"].append(ms)
            res["kps"].append(k.astype(np.float32))
            res["scores"].append(s.astype(np.float16))
            res["boxes"].append(bx.astype(np.float32))
            res["piece"].append(np.full(len(fr), p_i, np.int16))
            res["lost"].append(lf.astype(bool))
            if lost:
                notes.append(f"조각{p_i}:사람 놓침 {lost}회")
        if res["frame"]:
            arr = {k2: np.concatenate(v) for k2, v in res.items()}
            K, S = arr["kps"], arr["scores"].astype(np.float32)
            ok = S[:, L_SH] > 0.3
            back = float(np.mean(K[ok, L_SH, 0] < K[ok, R_SH, 0])) if ok.any() else np.nan
            np.savez_compressed(out_f, fps=fps, step=step, model="RTMW-l " + POSE_URLS["RTMW-l"].rsplit("/", 1)[-1],
                                code=CODE_VERSION, pieces=json.dumps(piece_info), **arr)
            log_rows.append(dict(file=name, pieces=len(pieces), frames=len(arr["frame"]), sec=round(time.time() - t0, 1),
                                 back_ratio=round(back, 3), mean_score=round(float(S[:, 5:17].mean()), 3),
                                 notes="; ".join(notes)))
        else:
            log_rows.append(dict(file=name, pieces=len(pieces), frames=0, sec=round(time.time() - t0, 1), back_ratio="",
                                 mean_score="", notes="; ".join(notes)))
        el = time.time() - t_start
        print(f"[{n_i}/{len(names)}] {len(arr['frame']) if res['frame'] else 0} frames, {time.time() - t0:.0f}s, total {el / 60:.1f} min", flush=True)
        # 매 영상마다 기록을 덧붙여 둔다 (끊겨도 남게)
        pd.DataFrame(log_rows[-1:]).to_csv(OUT / "extract_log.csv", mode="a", index=False, encoding="utf-8-sig",
                                           header=not (OUT / "extract_log.csv").exists())
        if amb_rows:
            # 일부 영상만 다시 돌려도 다른 영상의 기록은 남긴다 (v2)
            amb_f = OUT / "헷갈리는_조각.csv"
            old = pd.read_csv(amb_f) if amb_f.exists() else pd.DataFrame(columns=["file"])
            new = pd.DataFrame(amb_rows)
            pd.concat([old[~old.file.isin(new.file)], new]).to_csv(amb_f, index=False, encoding="utf-8-sig")
    print("done", flush=True)


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
