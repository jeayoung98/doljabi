"""검출 라벨 기준이 데이터셋끼리, 그리고 우리 라벨과 같은지 본다 (11/05).

종류 진단의 (a)·(b)처럼 검출(hold / volume)에도 라벨 기준이 맞는지 먼저 본다. 1280 학습 모델이 공개 데이터 점수는 올랐는데
우리 벽에서 볼륨·큰 홀드를 더 못 잡고 홀드↔볼륨을 더 헷갈려서다.
- 출처: 검출 학습 데이터 detect_v1(train+valid)의 v2 콜라주(640x640 제품 사진), v2 원본(벽 사진), ascent(벽 사진)
        + 우리 검증셋(탑·번호표 벽) 대표 사진 3장(use=dev 라벨만. 테스트셋(갈색띠·분홍노랑 벽)은 안 읽는다)
- 숫자(사진 크기에 대한 상대 크기 = sqrt(외곽선 넓이 / 사진 넓이)):
  - 사진당 홀드·볼륨 수, 볼륨 있는 사진 비율
  - 홀드·볼륨 크기 분포. 큰 홀드가 볼륨만 한지(홀드와 볼륨 크기가 얼마나 겹치는지)
  - 볼륨 위 홀드를 어떻게 그렸나: 홀드 넓이의 50% 이상이 볼륨 외곽선 안(볼륨을 홀드 밑까지 덮어 그림) /
    홀드 가운데가 볼륨 볼록 껍질 안인데 볼륨 외곽선과 20% 미만 겹침(볼륨에서 홀드를 오려 냄)
- 그림: 출처마다 무작위 벽 사진 6장에 라벨 겹치기(초록 hold, 파랑 volume), 가장 큰 홀드 12개 / 가장 작은 볼륨 12개 잘라 보기
결과: datasets/_cache/detect_check/report.txt, sheet_*.jpg
실행: .venv\\Scripts\\python.exe scripts\\detect_label_check.py
"""
import collections
import csv
import glob
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_crop import FIELD_SPLIT, FIELD_SRC, longpath, read_image  # noqa: E402

ROOT = "C:/ssafy/ai"
DET = f"{ROOT}/datasets/detect_v1"
OUT = f"{ROOT}/datasets/_cache/detect_check"
R = 768                      # 겹침 계산용 래스터 긴 변
random.seed(0)


def load_open():
    """[(출처, 사진 경로, W, H, [(cls, 정규화 외곽선 Nx2)])]"""
    out = []
    for sp in ("train", "valid"):
        for ip in sorted(glob.glob(f"{DET}/{sp}/images/*")):
            stem = os.path.splitext(os.path.basename(ip))[0]
            lp = f"{DET}/{sp}/labels/{stem}.txt"
            img = cv2.imread(ip, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
            H, W = img.shape[:2]
            src = "ascent" if stem.startswith("ascent") else ("v2 콜라주" if (W, H) == (640, 640) else "v2 원본")
            objs = []
            if os.path.exists(lp):
                for l in open(lp, encoding="utf-8"):
                    p = l.split()
                    if len(p) >= 7:
                        objs.append((int(p[0]), np.array(p[1:], np.float32).reshape(-1, 2)))
            out.append((src, ip, W, H, objs))
    return out


def load_ours():
    split = {int(r["ann_id"]): r for r in csv.DictReader(open(FIELD_SPLIT, encoding="utf-8-sig"))}
    rv = json.load(open(os.path.join(FIELD_SRC, "field_1026_reviewed.json"), encoding="utf-8"))
    out = []
    for im in rv["images"]:
        anns = [a for a in rv["annotations"] if a["image_id"] == im["id"]]
        if {split[a["id"]]["photo_split"] for a in anns} != {"dev"}:
            continue                                   # 테스트 대표 사진은 안 읽는다
        W, H = im["width"], im["height"]
        objs = []
        for a in anns:
            s = split[a["id"]]
            if s["use"] != "dev":
                continue
            for seg in a["segmentation"]:
                if len(seg) >= 6:
                    objs.append((1 if s["hold_type"] == "volume" else 0, np.array(seg, np.float32).reshape(-1, 2) / [W, H]))
        p = os.path.join(FIELD_SRC, f"{im['file_name'].split('/')[1]} (1)", os.path.basename(im["file_name"]))
        out.append(("우리 탑·번호표 벽", p, W, H, objs))
    return out


def analyse(items):
    st = collections.defaultdict(lambda: collections.defaultdict(list))
    for src, ip, W, H, objs in items:
        k = R / max(W, H)
        w, h = max(1, round(W * k)), max(1, round(H * k))
        masks = []
        for c, poly in objs:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(poly * [w, h]).astype(np.int32)], 1)
            masks.append((c, m.astype(bool), poly))
        vols = [m for c, m, _ in masks if c == 1]
        vol_union = np.any(vols, axis=0) if vols else np.zeros((h, w), bool)
        hulls = []
        for c, m, poly in masks:
            if c == 1:
                hm = np.zeros((h, w), np.uint8)
                cv2.fillPoly(hm, [cv2.convexHull(np.round(poly * [w, h]).astype(np.int32))], 1)
                hulls.append(hm.astype(bool))
        hull_union = np.any(hulls, axis=0) if hulls else np.zeros((h, w), bool)
        s = st[src]
        s["n_img"].append(1)
        s["n_hold"].append(sum(c == 0 for c, _, _ in masks))
        s["n_vol"].append(len(vols))
        for c, m, poly in masks:
            area = m.sum()
            if area == 0:
                continue
            rel = np.sqrt(area / (w * h))
            s["rel_hold" if c == 0 else "rel_vol"].append(rel)
            if c == 0 and vols:
                inside = (m & vol_union).sum() / area
                cy, cx = np.argwhere(m).mean(0).astype(int)
                if inside >= 0.5:
                    s["hold_on_vol_cover"].append(1)
                elif hull_union[cy, cx] and inside < 0.2:
                    s["hold_on_vol_cut"].append(1)
    return st


def pct(v, q):
    return np.percentile(v, q) if len(v) else float("nan")


def sheet_overlay(items, src, n=6, out=None):
    pick = [it for it in items if it[0] == src]
    pick = random.sample(pick, min(n, len(pick)))
    tiles = []
    for _, ip, W, H, objs in pick:
        img = read_image(ip)
        k = 900 / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        for c, poly in sorted(objs, key=lambda t: -t[0]):
            cv2.polylines(img, [np.round(poly * [w, h]).astype(np.int32)], True, (255, 120, 0) if c == 1 else (0, 220, 0), 3 if c == 1 else 2)
        tiles.append(cv2.copyMakeBorder(img, 0, 900 - h, 0, 900 - w, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
    while len(tiles) % 2:
        tiles.append(np.full((900, 900, 3), 40, np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(longpath(out))


def sheet_extremes(items, src, out):
    """가장 큰 홀드 12개(윗줄 두 줄) / 가장 작은 볼륨 12개(아랫줄 두 줄)를 잘라 본다."""
    objs = []
    for _, ip, W, H, ob in items:
        if _ != src:
            continue
        for c, poly in ob:
            p = poly * [W, H]
            x0, y0 = p.min(0)
            x1, y1 = p.max(0)
            area = cv2.contourArea(np.round(p).astype(np.int32))
            objs.append((c, np.sqrt(max(area, 1) / (W * H)), ip, p, (x0, y0, x1, y1)))
    big_h = sorted([o for o in objs if o[0] == 0], key=lambda o: -o[1])[:12]
    small_v = sorted([o for o in objs if o[0] == 1], key=lambda o: o[1])[:12]
    cache = {}
    tiles = []
    for o in big_h + small_v:
        c, rel, ip, p, (x0, y0, x1, y1) = o
        if ip not in cache:
            cache[ip] = read_image(ip)
        img = cache[ip]
        mw, mh = (x1 - x0) * 0.3 + 5, (y1 - y0) * 0.3 + 5
        X0, Y0 = int(max(0, x0 - mw)), int(max(0, y0 - mh))
        X1, Y1 = int(min(img.shape[1], x1 + mw)), int(min(img.shape[0], y1 + mh))
        crop = img[Y0:Y1, X0:X1].copy()
        cv2.polylines(crop, [np.round(p - [X0, Y0]).astype(np.int32)], True, (255, 120, 0) if c == 1 else (0, 220, 0),
                      max(2, round(max(crop.shape[:2]) / 150)))
        k = 220 / max(crop.shape[:2])
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * k)), max(1, round(crop.shape[0] * k))))
        t = np.full((240, 240, 3), 40, np.uint8)
        t[:crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(t, f"{'H' if c == 0 else 'V'} {rel:.3f}", (4, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.full((240, 240, 3), 40, np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(longpath(out))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    items = load_open() + load_ours()
    st = analyse(items)
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(s)
    order = ["v2 콜라주", "v2 원본", "ascent", "우리 탑·번호표 벽"]
    say("출처 | 사진 | 사진당 홀드 / 볼륨 | 볼륨 있는 사진 | 홀드 크기 p50 / p90 / p99 | 볼륨 크기 p10 / p50 / p90 | "
        "볼륨 p10 보다 큰 홀드 | 볼륨 위 홀드: 덮어 그림 / 오려 냄")
    for src in order:
        s = st[src]
        n = len(s["n_img"])
        rh, rv = np.array(s["rel_hold"]), np.array(s["rel_vol"])
        big = (rh > pct(rv, 10)).mean() * 100 if len(rv) else float("nan")
        say(f"{src} | {n} | {np.mean(s['n_hold']):.1f} / {np.mean(s['n_vol']):.2f} | "
            f"{np.mean(np.array(s['n_vol']) > 0) * 100:.0f}% | "
            f"{pct(rh, 50):.3f} / {pct(rh, 90):.3f} / {pct(rh, 99):.3f} | "
            f"{pct(rv, 10):.3f} / {pct(rv, 50):.3f} / {pct(rv, 90):.3f} | {big:.1f}% | "
            f"{len(s['hold_on_vol_cover'])} / {len(s['hold_on_vol_cut'])}")
    say("\n(크기 = sqrt(외곽선 넓이 / 사진 넓이). '볼륨 p10 보다 큰 홀드' 가 크면 큰 홀드와 작은 볼륨의 크기가 겹친다)")
    for src in ("v2 원본", "ascent"):
        sheet_overlay(items, src, out=os.path.join(OUT, f"sheet_overlay_{src.replace(' ', '_')}.jpg"))
    for src in order:
        sheet_extremes(items, src, os.path.join(OUT, f"sheet_extremes_{src.replace(' ', '_').replace('·', '_')}.jpg"))
    say(f"\n그림: {OUT}")
    open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(log))


if __name__ == "__main__":
    main()
