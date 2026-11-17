"""우리 검증셋(탑·번호표 벽) 사진을 검출 학습에 넣을 수 있게 정리한다 (11/06, 만드는 중).

지금 단계: 가릴 곳을 회색으로 칠한 미리보기만 만든다(사용자 확인용). 학습 데이터(YOLO 형식) 쓰기는 확인 뒤에 붙인다.
- 쓰는 사진: 묶음 1·5(탑), 7(번호표 벽)의 대표 사진 + 근처 사진. 테스트셋(갈색띠·분홍노랑 벽) 묶음 2·3·4·6·14 는 읽지 않는다.
- 라벨: field_split.csv 의 use=dev 외곽선. hold_type=volume 은 volume, 나머지는 hold(다운홀드 포함, 11/06 사용자 결정).
  - #515 는 사용자 확인(11/06)으로 volume 으로 덮어쓴다(원래 sloper). 팀 원본 JSON 은 안 고친다.
- 회색으로 칠하는 곳:
  1. 테스트 벽·별도 벽·경계(use=exclude, 오라벨 제외)가 찍힌 부분. 라벨 없는 부분까지 덮으려고, 사진의 각 점을
     "가장 가까운 개발 벽 외곽선"과 "가장 가까운 빼는 외곽선" 중 빼는 쪽이 더 가까우면 칠한다(넉넉하게 조금 넓힘).
     개발 벽 외곽선 자체는 칠하지 않는다.
  2. 사람: COCO 사전학습 yolo11s-seg 로 찾은 person(신뢰도 >= 0.3)을 넓혀서 칠한다. 얼굴이 서버에 안 올라가게.
  3. 개발 벽 라벨 바깥: 개발 벽 외곽선 전체의 볼록 껍질을 조금(사진 긴 변의 3%) 넓힌 바깥을 칠한다.
     뒤쪽 다른 벽(테스트셋 분홍노랑 벽일 수도 있음)과 근처 사진에서 라벨 없이 더 찍힌 영역의 홀드를 배경으로 배우지 않게.
     대신 천장처럼 홀드가 아닌 배경 예시도 줄어든다(공개 데이터의 배경으로 대신한다).
- 오라벨(천장 조명)은 칠하지 않는다(홀드가 아닌 것의 예로 남긴다).
결과(미리보기): datasets/_cache/field_detect/preview/*.jpg
실행: .venv\\Scripts\\python.exe scripts\\build_field_detect.py [--all]   (--all 이 없으면 대표 사진 3장 + 근처 사진 묶음마다 2장)
"""
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_crop import FIELD_SPLIT, FIELD_SRC, longpath, read_image  # noqa: E402

ROOT = "C:/ssafy/ai"
OUT = f"{ROOT}/datasets/_cache/field_detect"
DEV_GROUPS = {"1", "5", "7"}
FORCE_VOLUME = {515}
GRAY = 114
Q = 4                          # 칠할 곳 계산 배율(1/4)


def load_photos():
    """{사진 경로: [(polys(원본 좌표 리스트), use, reason, cls, 원본 라벨 id)]}"""
    split = {int(r["ann_id"]): r for r in csv.DictReader(open(FIELD_SPLIT, encoding="utf-8-sig"))}
    rv = json.load(open(os.path.join(FIELD_SRC, "field_1026_reviewed.json"), encoding="utf-8"))
    al = json.load(open(os.path.join(FIELD_SRC, "field_1026_all.json"), encoding="utf-8"))

    def path(im):
        g = im["file_name"].split("/")[1]
        return g, os.path.join(FIELD_SRC, f"{g} (1)", os.path.basename(im["file_name"]))

    def entry(a, src_id):
        s = split[src_id]
        polys = [np.array(seg, np.float32).reshape(-1, 2) for seg in a["segmentation"] if len(seg) >= 6]
        cls = 1 if (s["hold_type"] == "volume" or src_id in FORCE_VOLUME) else 0
        return polys, s["use"], s["reason"], cls, src_id
    photos = collections.defaultdict(list)
    rep_of = {}
    for im in rv["images"]:
        g, p = path(im)
        if g not in DEV_GROUPS:
            continue
        rep_of[p] = True
        for a in rv["annotations"]:
            if a["image_id"] == im["id"]:
                photos[p].append(entry(a, a["id"]))
    first = {}
    nm = {im["id"]: os.path.basename(im["file_name"]) for im in rv["images"]}
    for a in rv["annotations"]:
        first[nm[a["image_id"]]] = min(first.get(nm[a["image_id"]], a["id"]), a["id"])
    imgs = {im["id"]: im for im in al["images"]}
    for a in al["annotations"]:
        at = a["attributes"]
        if "prop_src_id" not in at:
            continue
        g, p = path(imgs[a["image_id"]])
        if g not in DEV_GROUPS:
            continue
        photos[p].append(entry(a, first[at["propagated_from"]] + at["prop_src_id"] - 1))
    return photos, rep_of


def leak_mask(objs, h, w):
    """빼는 벽(테스트 벽·별도 벽·경계)에 더 가까운 점들. (h, w) 는 1/Q 크기."""
    dev = np.zeros((h, w), np.uint8)
    ex = np.zeros((h, w), np.uint8)
    for polys, use, reason, cls, _ in objs:
        if use == "dev":
            tgt = dev
        elif use in ("exclude", "test") and not reason.startswith("오라벨"):
            tgt = ex
        else:
            continue
        for p in polys:
            cv2.fillPoly(tgt, [np.round(p / Q).astype(np.int32)], 1)
    if ex.sum() == 0:
        return np.zeros((h, w), bool), dev.astype(bool)
    d_dev = cv2.distanceTransform((1 - dev).astype(np.uint8), cv2.DIST_L2, 5)
    d_ex = cv2.distanceTransform((1 - ex).astype(np.uint8), cv2.DIST_L2, 5)
    m = (d_ex < d_dev).astype(np.uint8)
    k = max(3, int(0.025 * max(h, w)))           # 경계에 걸친 테스트 벽 조각까지 덮게 넉넉히(11/06 미리보기에서 0.01 은 조금 남음)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    m[dev.astype(bool)] = 0                       # 개발 벽 외곽선은 칠하지 않는다
    return m.astype(bool), dev.astype(bool)


def right_cut(dev, h, w):
    """탑 사진(묶음 1·5): 줄마다 개발 벽 라벨의 가장 오른쪽보다 더 오른쪽을 칠한다.
    11/06 사용자 확인: 탑 오른쪽 모서리 너머로 갈색띠 벽(테스트셋)의 초록 볼륨이 보였다(201622 등 7장). 라벨이 없어 다른 방법으로는 안 가려졌다."""
    xs = np.where(dev.any(1), (dev * np.arange(w)[None, :]).max(1), -1).astype(float)
    win = max(2, int(0.01 * h))                   # 5% 는 초록 삼각 홀드 아래 줄까지 경계를 넓혀 갈색띠 벽 초록이 남음
    ys = np.where(xs >= 0)[0]
    if len(ys) == 0:
        return np.zeros((h, w), bool)
    xs[xs < 0] = np.interp(np.where(xs < 0)[0], ys, xs[ys])     # 라벨 없는 줄은 위아래에서 채움
    xr = np.array([xs[max(0, y - win):y + win + 1].max() for y in range(h)])   # 근처 줄 중 가장 오른쪽
    margin = int(0.002 * w)                       # 1% 는 201622 흰 홀드 오른쪽에 초록이 조금 남음
    return np.arange(w)[None, :] > (xr[:, None] + margin)


def outside_mask(objs, h, w):
    pts = [np.round(p / Q).astype(np.int32) for polys, use, _, _, _ in objs if use == "dev" for p in polys]
    m = np.zeros((h, w), np.uint8)
    if pts:
        cv2.fillPoly(m, [cv2.convexHull(np.concatenate(pts))], 1)
        k = max(3, int(0.03 * max(h, w)))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    return m == 0


def person_mask(model, img, h, w):
    r = model.predict(img, imgsz=1280, conf=0.3, classes=[0], verbose=False, retina_masks=False)[0]
    m = np.zeros((h, w), np.uint8)
    if r.masks is not None:
        for poly in r.masks.xy:
            if len(poly) >= 3:
                cv2.fillPoly(m, [np.round(poly / Q).astype(np.int32)], 1)
        for b in r.boxes.xyxy.cpu().numpy():             # 마스크가 덜 덮을 때를 대비해 상자 위쪽(머리)도 칠한다
            x0, y0, x1, y1 = (b / Q).astype(int)
            cv2.rectangle(m, (x0, y0), (x1, y0 + (y1 - y0) // 3), 1, -1)
    k = max(3, int(0.006 * max(h, w)))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))).astype(bool)


def unlabeled_candidates(det, img, objs, gray_q):
    """라벨 없는 물체 후보: 기존 검출 모델(640 학습, 사진 긴 변 1920·입력 1280)이 찾은 것 중
    개발 벽 라벨과 30% 미만 겹치고, 칠한 곳 밖에 절반 이상 보이는 것. 반환: [(conf, cls, M(배율 S))]"""
    import eval_detect_field as ed
    H, W = img.shape[:2]
    shape = (int(H * ed.S), int(W * ed.S))
    dev = np.zeros(shape, np.uint8)
    for polys, use, _, _, _ in objs:
        if use == "dev":
            for p in polys:
                cv2.fillPoly(dev, [np.round(p * ed.S).astype(np.int32)], 1)
    dev = dev.astype(bool)
    gray = cv2.resize(gray_q.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    cands = []
    for c, k, m in sorted(ed.predict(det, img, 1280, shape, 1920), key=lambda t: -t[0]):
        if c < 0.2 or m.inside(dev) >= 0.3 or m.inside(gray) > 0.5:
            continue
        if any(ed.iou(m, o[2]) > 0.5 for o in cands):       # 홀드·볼륨으로 겹쳐 나온 같은 물체
            continue
        cands.append((c, k, m))
    return cands


def m_to_full(m, S, H, W, Qd=1):
    """배율 S 의 M → (H/Qd, W/Qd) bool 배열."""
    small = np.zeros((int(H * S), int(W * S)), np.uint8)
    small[m.y0:m.y1, m.x0:m.x1] = m.arr
    return cv2.resize(small, (W // Qd, H // Qd), interpolation=cv2.INTER_NEAREST).astype(bool)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from PIL import Image, ImageDraw, ImageFont
    from ultralytics import YOLO
    import eval_detect_field as ed
    coco = YOLO(f"{ROOT}/yolo11s-seg.pt")
    det = YOLO(f"{ROOT}/runs/detect_v1_640/weights/best.pt")
    font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 40)
    cand_tiles, cand_rec = [], []
    photos, rep_of = load_photos()
    sel = sorted(photos)
    if "--all" not in sys.argv:
        by_g = collections.defaultdict(list)
        for p in sel:
            by_g[os.path.basename(os.path.dirname(p))].append(p)
        sel = [p for p in sel if p in rep_of] + [q for g in sorted(by_g) for q in [x for x in by_g[g] if x not in rep_of][:2]]
    os.makedirs(f"{OUT}/preview", exist_ok=True)
    for p in sel:
        img = read_image(p)
        H, W = img.shape[:2]
        h, w = H // Q, W // Q
        objs = photos[p]
        lm, dev = leak_mask(objs, h, w)
        pm = person_mask(coco, img, h, w)
        om = outside_mask(objs, h, w)
        g = os.path.basename(os.path.dirname(p)).split(" ")[0]
        if g in ("1", "5") and "--no-rightcut" not in sys.argv:                                # 탑: 오른쪽 모서리 너머(갈색띠 벽) 칠하기
            om |= right_cut(dev, h, w)
        om[dev] = False
        gray_q = lm | pm | om
        cands = unlabeled_candidates(det, img, objs, gray_q)
        is_rep = p in rep_of
        cm = np.zeros((h, w), bool)
        if not is_rep:                                    # 근처 사진: 라벨 없는 후보는 자동으로 칠한다
            for c, k, m in cands:
                cm |= m_to_full(m, ed.S, H, W, Q)
            cm = cv2.dilate(cm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        full = cv2.resize((gray_q | cm).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        out = img.copy()
        out[full] = GRAY
        os.makedirs(f"{OUT}/masked", exist_ok=True)       # 테스트 벽이 다 가려졌는지 사용자 확인용(칠하기만, 선 없음)
        cv2.imencode(".jpg", cv2.resize(out, (W // 2, H // 2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])[1] \
            .tofile(longpath(f"{OUT}/masked/{g}_{'대표' if is_rep else '근처'}_{os.path.splitext(os.path.basename(p))[0]}.jpg"))
        if is_rep:                                        # 확인 페이지용: 칠하기만 한 깨끗한 절반 크기 그림
            os.makedirs(f"{OUT}/review", exist_ok=True)
            cv2.imencode(".jpg", cv2.resize(out, (W // 2, H // 2), interpolation=cv2.INTER_AREA),
                         [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(longpath(f"{OUT}/review/{g}.jpg"))
        if is_rep:                                        # 대표 사진: 후보에 번호를 붙여 사용자 확인
            for i, (c, k, m) in enumerate(cands, 1):
                cid = f"{g}-{i}"
                mk = m_to_full(m, ed.S, H, W).astype(np.uint8)
                cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, cs, -1, (0, 230, 255), 6)
                ys, xs = np.nonzero(mk)
                x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
                cand_rec.append({"id": cid, "image": p, "cls": int(k), "conf": round(c, 3),
                                 "polys": [cc.reshape(-1, 2).tolist() for cc in cs if len(cc) >= 3]})
                mw, mh = (x1 - x0) // 2 + 30, (y1 - y0) // 2 + 30
                X0, Y0, X1, Y1 = max(0, x0 - mw), max(0, y0 - mh), min(W, x1 + mw), min(H, y1 + mh)
                crop = img[Y0:Y1, X0:X1].copy()
                cv2.drawContours(crop, [cc - [X0, Y0] for cc in cs], -1, (0, 230, 255), max(2, (X1 - X0) // 80))
                kk = 200 / max(crop.shape[:2])
                crop = cv2.resize(crop, (max(1, round(crop.shape[1] * kk)), max(1, round(crop.shape[0] * kk))))
                t = np.full((250, 210, 3), 30, np.uint8)
                t[5:5 + crop.shape[0], 5:5 + crop.shape[1]] = crop
                ti = Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB))
                ImageDraw.Draw(ti).text((8, 205), cid, font=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 28), fill=(255, 230, 0))
                cand_tiles.append(np.array(ti))
                pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
                ImageDraw.Draw(pil).text((int(x1) + 8, int(y0) - 10), cid, font=font, fill=(255, 230, 0))
                out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        n_keep = 0
        for polys, use, reason, cls, sid in objs:
            if use != "dev":
                continue
            for q in polys:
                cv2.polylines(out, [np.round(q).astype(np.int32)], True, (255, 120, 0) if cls == 1 else (0, 220, 0), 6)
            n_keep += 1
        kind = "대표" if is_rep else "근처"
        tag = f"{g}_{kind}_{os.path.splitext(os.path.basename(p))[0]}"
        small = cv2.resize(out, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(longpath(f"{OUT}/preview/{tag}.jpg"))
        print(f"{tag}: 개발 벽 라벨 {n_keep}, 칠한 넓이 {full.mean() * 100:.1f}% "
              f"(빼는 벽 {lm.mean() * 100:.1f}%, 사람 {pm.mean() * 100:.1f}%, 라벨 바깥 {om.mean() * 100:.1f}%), "
              f"라벨 없는 후보 {len(cands)}개{'(번호 붙임)' if is_rep else '(칠함)'}", flush=True)
    if cand_tiles:
        while len(cand_tiles) % 8:
            cand_tiles.append(np.full((250, 210, 3), 30, np.uint8))
        sheet = np.vstack([np.hstack(cand_tiles[i:i + 8]) for i in range(0, len(cand_tiles), 8)])
        cname = sys.argv[sys.argv.index("--cand-out") + 1] if "--cand-out" in sys.argv else "candidates_rep"
        Image.fromarray(sheet).save(f"{OUT}/{cname}.jpg", quality=88)
        json.dump(cand_rec, open(f"{OUT}/{cname}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print("대표 사진 후보", len(cand_rec), "개 →", f"{OUT}/{cname}.jpg")


if __name__ == "__main__":
    main()
