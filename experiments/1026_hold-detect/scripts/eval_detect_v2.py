"""검출 모델을 우리 벽(detect_v2 사진·완료 라벨)으로 잰다 (11/06).

eval_detect_field.py 와 다른 점: 정답이 팀 원본 라벨이 아니라 학습 데이터와 같은 완료 라벨이다
(다운홀드·빠졌던 홀드·테이프·번호표 포함, #515 볼륨, #278 뺌). 사진도 학습 데이터와 같은 것(긴 변 1920, 회색 칠)을 쓴다.
- --wall tower(탑 벽 32장) | number(번호표 벽 14장). 벽 단위 엇갈림 평가에서는 그 벽을 학습에 안 넣은 모델만 잰다.
  tower 로 학습한 모델 → --wall number, number 로 학습한 모델 → --wall tower. 공개 데이터만 쓴 기존 모델은 둘 다 잴 수 있다.
- 클래스: 0 hold(다운홀드 포함), 1 volume, 2 tape. 공개 데이터만 쓴 모델(클래스 2개)은 tape 를 못 내므로 tape 재현율 0 이고,
  번호표를 홀드로 잡으면 홀드 틀린 검출로 센다(실제로 쓸 때도 틀린 것이므로).
- 회색 칠한 곳: 사진에서 114 근처 색이 넓게 이어진 곳으로 다시 찾는다. 예측 넓이의 절반 이상이 회색이면 세지 않는다.
  (확인용으로 정답 라벨 넓이 중 회색으로 찾힌 비율을 같이 적는다. 0 에 가까워야 한다)
- 매칭: 종류별로 신뢰도 높은 예측부터, 아직 안 맞은 정답과 외곽선 IoU >= 0.5 면 맞힘.
  볼륨은 홀드 정답 영역을 뺀 나머지끼리 비교(학습 overlap_mask 와 같은 기준). AP50 은 신뢰도 0.001 부터, 정밀도·재현율은 0.25 기준.
- 대표 사진(사람이 다 본 라벨)과 근처 사진(옮긴 라벨, 대표 사진보다 덜 정확)을 따로 적고 합계도 적는다.
- 마스크는 사진 크기(긴 변 1920) 그대로 비교한다.
결과: datasets/_cache/eval_detect_v2/<이름>/report.txt, report.json, 대표 사진 그림
실행: .venv\\Scripts\\python.exe scripts\\eval_detect_v2.py --weights runs\\detect_v1_640\\weights\\best.pt --wall number --imgsz 1280
"""
import argparse
import collections
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_detect_field as ed  # noqa: E402
from make_crop import longpath  # noqa: E402

ROOT = "C:/ssafy/ai"
CLS = ["hold", "volume", "tape"]
CONF, IOU_T = 0.25, 0.5
SIZE_BINS = [(0, 24), (24, 48), (48, 96), (96, 1e9)]       # 정답 홀드 sqrt(넓이), 긴 변 1920 기준 px


def read(p):
    return cv2.imdecode(np.fromfile(longpath(p), np.uint8), cv2.IMREAD_COLOR)


def gray_mask(img):
    g = (np.abs(img.astype(np.int16) - 114) <= 4).all(2).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return cv2.dilate(g, np.ones((5, 5), np.uint8)).astype(bool)


def load_gt(txt, W, H):
    out = []
    for line in open(txt, encoding="utf-8").read().split("\n"):
        v = line.split()
        if len(v) < 7:
            continue
        pts = (np.array(v[1:], np.float32).reshape(-1, 2) * [W, H]).round().astype(np.int32)
        out.append((int(v[0]), pts))
    return out


def build(gt_raw, shape):
    hold_full = np.zeros(shape, np.uint8)
    for c, pts in gt_raw:
        if c == 0:
            cv2.fillPoly(hold_full, [pts], 1)
    hold_full = hold_full.astype(bool)
    vols = []
    for c, pts in gt_raw:
        if c == 1:
            m = np.zeros(shape, np.uint8)
            cv2.fillPoly(m, [pts], 1)
            vols.append(m.astype(bool))
    gt = []                                              # (cls, M, M 비교용, sqrt넓이, 볼륨위)
    for c, pts in gt_raw:
        m = ed.mask_of([pts.astype(np.float32)], shape)
        if not m.area:
            continue
        if c == 1:
            gt.append((1, m, m.minus(hold_full), np.sqrt(m.area), False))
        else:
            gt.append((c, m, m, np.sqrt(m.area), c == 0 and any(m.inside(v) >= 0.5 for v in vols)))
    return gt, hold_full


def match(gt, preds, gray, hold_full):
    rec = {"pred": [], "hit": [False] * len(gt), "hit_any": [False] * len(gt)}
    for k in range(3):
        g_idx = [i for i, g in enumerate(gt) if g[0] == k]
        used = set()
        for j in sorted([j for j, p in enumerate(preds) if p[1] == k], key=lambda j: -preds[j][0]):
            c, _, pm = preds[j]
            pmc = pm.minus(hold_full) if k == 1 else pm
            best, bi = 0.0, -1
            for i in g_idx:
                if i not in used:
                    v = ed.iou(pmc, gt[i][2])
                    if v > best:
                        best, bi = v, i
            if best >= IOU_T:
                used.add(bi)
                rec["pred"].append((k, c, "tp", j))
                if c >= CONF:
                    rec["hit"][bi] = True
            elif pm.inside(gray) >= 0.5:
                rec["pred"].append((k, c, "ignore", j))
            else:
                rec["pred"].append((k, c, "fp", j))
    for i, g in enumerate(gt):
        rec["hit_any"][i] = any(p[0] >= CONF and ed.iou(p[2], g[1]) >= IOU_T for p in preds)
    return rec


def draw(img, gt, preds, rec, out):
    vis = img.copy()

    def contour(m, color, th):
        full = np.zeros(vis.shape[:2], np.uint8)
        full[m.y0:m.y1, m.x0:m.x1] = m.arr
        cs, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, color, th)
    for k, c, kind, j in rec["pred"]:
        if kind == "fp" and c >= CONF:
            contour(preds[j][2], (0, 230, 255), 2)
    for i, g in enumerate(gt):
        ok_col = {0: (0, 200, 0), 1: (255, 120, 0), 2: (255, 0, 255)}[g[0]]
        contour(g[1], ok_col if rec["hit"][i] else (0, 0, 255), 2)
    cv2.putText(vis, "green hold / blue volume / magenta tape = found, red = missed, yellow = false det",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(longpath(out))


def summarize(rows, pools, fps, say, title):
    say(f"\n== {title} ==")
    res = {}
    for k in range(3):
        g = [r for r in rows if r["cls"] == k]
        if not g:
            continue
        tp = sum(r["hit"] for r in g)
        fp = fps[k]
        P, R = tp / max(tp + fp, 1), tp / len(g)
        a = ed.ap(pools[k], len(g))
        res[CLS[k]] = {"n": len(g), "tp": tp, "fp": fp, "recall": R, "precision": P, "ap50": a}
        say(f"{CLS[k]:6s}: 정답 {len(g):4d} | AP50 {a:.3f} | 재현율 {R * 100:5.1f}% 정밀도 {P * 100:5.1f}% "
            f"(맞힘 {tp}, 놓침 {len(g) - tp}, 틀린 검출 {fp}) | 종류 상관없이 잡힘 {sum(r['hit_any'] for r in g)}/{len(g)}")
    hv = [r for r in rows if r["cls"] == 0 and r["on_vol"]]
    if hv:
        say(f"볼륨 위 홀드: {sum(r['hit'] for r in hv)}/{len(hv)}")
    say("홀드 크기별 재현율(sqrt(넓이), 긴 변 1920 기준): " + ", ".join(
        f"{lo:.0f}~{'' if hi > 1e8 else int(hi)}px {sum(r['hit'] for r in b)}/{len(b)}"
        for lo, hi in SIZE_BINS for b in [[r for r in rows if r["cls"] == 0 and lo <= r["size"] < hi]] if b))
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--wall", required=True, choices=["tower", "number"])
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    ed.S = 1.0                                            # 사진 크기 그대로 비교 (ed.predict·mask_of 가 이 값을 씀)
    run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.weights))))
    name = a.name or f"{run}_on_{a.wall}_im{a.imgsz}"
    out_dir = f"{ROOT}/datasets/_cache/eval_detect_v2/{name}"
    os.makedirs(out_dir, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(a.weights)
    log = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.append(s)
    imgs = sorted(glob.glob(f"{ROOT}/datasets/detect_v2/{a.wall}/images/*.jpg"))
    say(f"[검출 평가 v2] 모델 {a.weights} (클래스 {len(model.names)}개), 벽 {a.wall} {len(imgs)}장, 입력 {a.imgsz}, 사진 긴 변 1920(회색 칠)")
    t0 = time.time()
    groups = {"rep": ([], {k: [] for k in range(3)}, collections.Counter()), "near": ([], {k: [] for k in range(3)}, collections.Counter())}
    fp_cat = collections.Counter()
    gt_gray = []
    for ip in imgs:
        nm = os.path.splitext(os.path.basename(ip))[0]
        kind = "rep" if "_rep_" in nm else "near"
        img = read(ip)
        H, W = img.shape[:2]
        gray = gray_mask(img)
        gt_raw = load_gt(f"{ROOT}/datasets/detect_v2/{a.wall}/labels/{nm}.txt", W, H)
        gt, hold_full = build(gt_raw, (H, W))
        gt_gray.extend(g[1].inside(gray) for g in gt)
        preds = ed.predict(model, img, a.imgsz, (H, W), None)
        rec = match(gt, preds, gray, hold_full)
        rows, pools, fps = groups[kind]
        for k, c, kd, j in rec["pred"]:
            if kd != "ignore":
                pools[k].append((c, kd == "tp"))
            if kd == "fp" and c >= CONF:
                fps[k] += 1
                pm = preds[j][2]
                if any(g[0] == 2 and ed.inter(pm, g[1]) >= 0.3 * pm.area for g in gt) and k != 2:
                    cat = "테이프·번호표를 다른 것으로"
                elif any(ed.inter(pm, g[1]) >= 0.3 * pm.area for g in gt):
                    cat = "정답과 겹침(중복·종류 헷갈림·외곽선 어긋남)"
                else:
                    cat = "라벨 없는 곳"
                fp_cat[(kind, CLS[k], cat)] += 1
        for i, g in enumerate(gt):
            rows.append({"cls": g[0], "size": g[3], "on_vol": g[4], "hit": rec["hit"][i], "hit_any": rec["hit_any"][i], "photo": nm})
        if kind == "rep":
            draw(img, gt, preds, rec, f"{out_dir}/{nm}.jpg")
    say(f"확인: 정답 라벨 넓이 중 회색으로 찾힌 비율 평균 {np.mean(gt_gray) * 100:.2f}% (0 에 가까워야 함)")
    report = {"weights": a.weights, "wall": a.wall, "imgsz": a.imgsz}
    for kind, title in (("rep", "대표 사진(사람이 다 본 라벨)"), ("near", "근처 사진(옮긴 라벨)")):
        rows, pools, fps = groups[kind]
        if rows:
            report[kind] = summarize(rows, pools, fps, say, f"{title} {len({r['photo'] for r in rows})}장")
    rows = groups["rep"][0] + groups["near"][0]
    pools = {k: groups["rep"][1][k] + groups["near"][1][k] for k in range(3)}
    fps = groups["rep"][2] + groups["near"][2]
    report["all"] = summarize(rows, pools, fps, say, f"합계 {len(imgs)}장")
    say("\n틀린 검출(신뢰도>=0.25) 나누기: " + "; ".join(f"{k[0]} {k[1]} {k[2]} {v}" for k, v in sorted(fp_cat.items())))
    say(f"\n{time.time() - t0:.0f}초. 그림: {out_dir}")
    open(f"{out_dir}/report.txt", "w", encoding="utf-8").write("\n".join(log))
    json.dump(report, open(f"{out_dir}/report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
