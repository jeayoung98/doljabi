"""검출 학습 데이터 detect_v2: 공개 데이터(detect_v1) + 우리 검증셋(탑·번호표 벽) 46장 (11/06).

우리 사진 부분만 만든다. 공개 데이터는 detect_v1 을 그대로 쓰고, 묶는 일(사진 목록·반복 횟수·깨진 v2 사진 빼기)은
학습 스크립트(train_detect_v2.py)가 실행할 때 한다.

- 사진: 묶음 1·5(탑 벽, 32장)와 7(번호표 벽, 14장)의 대표 + 근처 사진. 테스트셋(갈색띠·분홍노랑 벽) 묶음은 안 읽는다.
- 클래스 3개: 0 hold(다운홀드·모름 포함), 1 volume, 2 tape(테이프·번호표, 판+끈 한 덩어리).
- 라벨
  - 대표 3장: 사용자가 고친 최종 라벨(field_1026_dev3_테이프자동.json). 원래 라벨 번호가 있는 것은 field_split 의 use=dev 만.
    #278(천장 조명 오라벨)은 뺀다(칠하지도 않는다. 홀드 아닌 것의 예).
  - 근처 43장: 팀이 옮겨 둔 기존 라벨(use=dev) + 대표 사진 새 라벨을 옮긴 것(near_new_labels.json).
    기존 라벨의 유형은 대표 사진 최종 라벨을 따른다(예: #515 볼륨). 대표 사진에서 지운 라벨은 근처 사진에서도 뺀다.
- 회색 칠(사용자가 확인한 build_field_detect.py 의 칠하기 그대로): 테스트 벽·별도 벽 쪽, 사람, 라벨 바깥, 탑 오른쪽 모서리 너머.
  근처 사진에는 더해서
  - 라벨 없는 물체 후보(기존 검출 모델이 찾았는데 어느 라벨과도 안 겹침) → 칠함(못 단 홀드를 배경으로 배우지 않게)
  - 새 라벨을 옮겼는데 모양이 안 맞은 자리, 사진 가장자리에 일부만 걸친 자리 → 칠함
- 라벨이 칠한 곳에 걸치면 보이는 부분만 남긴다. 절반 넘게 가려지면 라벨을 빼고 그 자리를 칠한다.
- 사진은 긴 변 1920 으로 줄여 저장(실제 입력 크기). 얼굴은 사람 칠하기로 가려진다.
결과: datasets/detect_v2/{tower,number,all}/{images,labels}  (tower = 탑 벽 32장, number = 번호표 벽 14장, all = 46장)
      확인 그림 datasets/_cache/field_detect/train_preview/*.jpg, 요약 datasets/detect_v2/build_log.json
실행: .venv\\Scripts\\python.exe scripts\\build_detect_v2.py
"""
import collections
import csv
import json
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_field_detect as bf  # noqa: E402
from make_crop import FIELD_SPLIT, longpath, read_image  # noqa: E402

ROOT = "C:/ssafy/ai"
FINAL = "C:/Users/SSAFY/Downloads/07_팀원간공유자료/01_1026암장홀드라벨링지원정리/검증셋3장_라벨링/field_1026_dev3_테이프자동.json"
NEAR_NEW = f"{ROOT}/datasets/_cache/field_detect/near_new_labels.json"
OUT = f"{ROOT}/datasets/detect_v2"
PREV = f"{ROOT}/datasets/_cache/field_detect/train_preview"
LONG = 1920
DROP_SRC = {278}
WALL = {"1": "tower", "5": "tower", "7": "number"}
CLS_COL = {0: (0, 220, 0), 1: (255, 140, 0), 2: (60, 60, 255)}


def cls_of(t):
    return 1 if t == "volume" else 2 if t == "tape" else 0


def poly_mask(poly, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m.astype(bool)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from ultralytics import YOLO
    import eval_detect_field as ed
    coco = YOLO(f"{ROOT}/yolo11s-seg.pt")
    det = YOLO(f"{ROOT}/runs/detect_v1_640/weights/best.pt")
    split = {int(r["ann_id"]): r for r in csv.DictReader(open(FIELD_SPLIT, encoding="utf-8-sig"))}
    final = json.load(open(FINAL, encoding="utf-8"))
    near_new = json.load(open(NEAR_NEW, encoding="utf-8"))["images"]
    photos, rep_of = bf.load_photos()

    # 대표 사진 최종 라벨: 사진 이름 -> [(외곽선, 유형, 원래 번호)], 원래 번호 -> 최종 유형
    fname = {im["id"]: im["file_name"] for im in final["images"]}
    rep_final = collections.defaultdict(list)
    src_type = {}
    for a in final["annotations"]:
        at = a["attributes"]
        poly = np.array(a["segmentation"][0], np.float32).reshape(-1, 2)
        rep_final[fname[a["image_id"]]].append((poly, at.get("hold_type"), at.get("src_ann_id")))
        if at.get("src_ann_id"):
            src_type[at["src_ann_id"]] = at.get("hold_type")
    deleted = set()                                     # 대표 사진에서 사용자가 지운 기존 라벨(use=dev 인데 최종에 없음)
    for p in rep_of:
        for polys, use, reason, cls, sid in photos[p]:
            if use == "dev" and sid not in src_type:
                deleted.add(sid)
    print("대표 사진에서 지운 기존 라벨:", sorted(deleted))

    for wall in ("tower", "number", "all"):
        for sub in ("images", "labels"):
            d = f"{OUT}/{wall}/{sub}"
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d)
        cache = f"{OUT}/{wall}/labels.cache"
        if os.path.exists(cache):
            os.remove(cache)
    os.makedirs(PREV, exist_ok=True)
    log = {"note": "detect_v2 우리 사진 부분 만들기 기록", "photos": {}}
    total = collections.Counter()
    for p in sorted(photos):
        g = os.path.basename(os.path.dirname(p)).split(" ")[0]
        is_rep = p in rep_of
        stem = os.path.splitext(os.path.basename(p))[0]
        name = f"g{g}_{'rep' if is_rep else 'near'}_{stem.replace('(', '_').replace(')', '')}"
        img = read_image(p)
        H, W = img.shape[:2]
        h, w = H // bf.Q, W // bf.Q
        objs = photos[p]

        # 1) 라벨 모으기 (원본 좌표)
        labels = []                                     # (외곽선, 클래스, 출처)
        if is_rep:
            for poly, t, sid in rep_final[os.path.basename(p)]:
                if t == "nothold" or sid in DROP_SRC:
                    continue
                if sid and split[sid]["use"] != "dev":
                    continue
                labels.append((poly, cls_of(t), "기존" if sid else "새"))
        else:
            for polys, use, reason, cls, sid in objs:
                if use != "dev" or sid in DROP_SRC or sid in deleted:
                    continue
                t = src_type.get(sid)
                c = cls_of(t) if t else cls
                for q in polys:
                    labels.append((q, c, "기존"))
            nn = near_new.get(p, {"new": [], "rejected": []})
            for a in nn["new"]:
                labels.append((np.array(a["segmentation"][0], np.float32).reshape(-1, 2), cls_of(a["hold_type"]), "옮긴 새"))

        # 2) 회색 칠 (1/4 크기, 사용자 확인한 방식 그대로)
        lm, dev = bf.leak_mask(objs, h, w)
        pm = bf.person_mask(coco, img, h, w)
        om = bf.outside_mask(objs, h, w)
        if g in ("1", "5"):
            om |= bf.right_cut(dev, h, w)
        om[dev] = False
        gray_q = lm | pm | om
        cm = np.zeros((h, w), np.uint8)
        n_cand = n_rej = 0
        if not is_rep:
            objs2 = list(objs) + [([q], "dev", "", c, -1) for q, c, src in labels if src == "옮긴 새"]
            for c, k, m in bf.unlabeled_candidates(det, img, objs2, gray_q):
                cm |= bf.m_to_full(m, ed.S, H, W, bf.Q).astype(np.uint8)
                n_cand += 1
            for a in near_new.get(p, {"rejected": []})["rejected"]:
                q = np.array(a["segmentation"][0], np.float32).reshape(-1, 2)
                cv2.fillPoly(cm, [np.round(q / bf.Q).astype(np.int32)], 1)
                n_rej += 1
            cm = cv2.dilate(cm, np.ones((5, 5), np.uint8))

        # 3) 출력 크기로 줄이고 라벨 자르기
        s = LONG / max(H, W)
        Wo, Ho = round(W * s), round(H * s)
        gray = cv2.resize((gray_q | cm.astype(bool)).astype(np.uint8), (Wo, Ho), interpolation=cv2.INTER_NEAREST).astype(bool)
        masks = [poly_mask(q * s, (Ho, Wo)) for q, c, src in labels]
        keep = []
        for (q, c, src), m in zip(labels, masks):
            a0 = m.sum()
            keep.append(a0 >= 16 and (m & ~gray).sum() >= 0.5 * a0)
        kept_u = np.zeros((Ho, Wo), bool)
        drop_u = np.zeros((Ho, Wo), bool)
        for m, k in zip(masks, keep):
            if k:
                kept_u |= m
            else:
                drop_u |= m
        gray |= drop_u & ~kept_u                        # 빠진 라벨 자리는 칠한다(라벨 없는 홀드 조각을 배경으로 배우지 않게)
        lines, drawn = [], []
        dropped = collections.Counter()
        for (q, c, src), m, k in zip(labels, masks, keep):
            if not k:
                dropped[(c, src)] += 1
                continue
            vis = (m & ~gray).astype(np.uint8)
            cs, _ = cv2.findContours(vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cc = max(cs, key=cv2.contourArea)
            cc = cv2.approxPolyDP(cc, 1.0, True).reshape(-1, 2)
            if len(cc) < 3:
                dropped[(c, src)] += 1
                continue
            xy = (cc / [Wo, Ho]).clip(0, 1).flatten()
            lines.append(f"{c} " + " ".join(f"{v:.5f}" for v in xy))
            drawn.append((cc, c))
        out = cv2.resize(img, (Wo, Ho), interpolation=cv2.INTER_AREA)
        out[gray] = bf.GRAY
        for wall in (WALL[g], "all"):
            cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(longpath(f"{OUT}/{wall}/images/{name}.jpg"))
            open(f"{OUT}/{wall}/labels/{name}.txt", "w").write("\n".join(lines) + "\n")
        vis_img = out.copy()
        for cc, c in drawn:
            cv2.polylines(vis_img, [cc.astype(np.int32)], True, CLS_COL[c], 2)
        cv2.imencode(".jpg", vis_img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(longpath(f"{PREV}/{name}.jpg"))
        n_cls = collections.Counter(c for cc, c in drawn)
        total.update({f"cls{c}": n for c, n in n_cls.items()})
        total["photos"] += 1
        log["photos"][name] = {"src": p, "wall": WALL[g], "rep": is_rep, "labels": {str(c): n_cls[c] for c in range(3)},
                               "dropped": {f"{c}/{src}": n for (c, src), n in dropped.items()},
                               "gray_pct": round(float(gray.mean() * 100), 1), "cand_gray": n_cand, "rejected_gray": n_rej}
        print(f"{name}: 홀드 {n_cls[0]} 볼륨 {n_cls[1]} 테이프 {n_cls[2]} | 칠해서 뺀 라벨 {dict(dropped)} | "
              f"칠한 넓이 {gray.mean() * 100:.1f}% (후보 {n_cand}, 안 맞은 자리 {n_rej})", flush=True)
    log["total"] = dict(total)
    json.dump(log, open(f"{OUT}/build_log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("합계:", dict(total))


if __name__ == "__main__":
    main()
