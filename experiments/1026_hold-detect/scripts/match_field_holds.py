"""우리 암장(10/26) 대표 사진 7장끼리 같은 실물 홀드를 찾는다.

같은 벽을 여러 각도에서 찍어 사진마다 따로 라벨했기 때문에, 한 홀드가 여러 사진에 들어 있을 수 있다.
테스트 벽 사진에 개발 벽 홀드가 섞이면 테스트가 깨지므로, 겹치는 홀드를 찾아 하나로 묶는다.

- 사진 짝마다 특징점을 맞추고, 벽 면이 여러 개라 호모그래피(평면)를 여러 번 찾는다.
  같은 구조물을 반대쪽에서 찍은 사진(W1026_1 - W1026_5)은 SIFT 로는 못 맞춰서, 기울어진 시점을
  흉내 내는 ASIFT(cv2.AffineFeature)도 같이 쓰고 두 결과를 합친다.
- 한 사진의 외곽선을 그 근처 특징점이 따르는 평면으로 다른 사진에 옮기고, 많이 겹치면(IoU) 같은 홀드로 본다.
- 결과: 짝 목록 pair_matches.csv, 실물 홀드 묶음 physical_holds.csv, 짝 그림 pairs/*.jpg
- 팀원 드라이브 폴더는 읽기만 한다. 결과는 datasets/_cache/field1026/match 에 쓴다 (다시 돌리면 덮어쓴다).

실행: .venv\\Scripts\\python.exe scripts\\match_field_holds.py
"""
import csv
import itertools
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")

SRC = "H:/내 드라이브/돌잡이_영상/07_팀원간공유자료/01_1026암장홀드라벨링지원정리"
OUT = "C:/ssafy/ai/datasets/_cache/field1026/match"
SPLIT = {"W1026_1": "test", "W1026_5": "test", "W1026_6": "test",   # HANDOFF 벽 분할 (11/04 고정)
         "W1026_2": "dev", "W1026_7": "dev"}
SCALE = 0.5          # 특징점·외곽선 계산 해상도 (4000x3000 -> 2000x1500). 원본 해상도는 벽 무늬 특징점만 늘어 오히려 덜 맞췄다
CONTRAST = 0.02      # SIFT contrastThreshold (기본 0.04). 낮출수록 특징점이 늘어난다
RATIO = 0.8          # Lowe ratio test
RANSAC_PX = 4.0      # 호모그래피 허용 오차 (SCALE 기준 픽셀)
MIN_INLIERS = 15     # 이보다 근거가 적은 평면은 버린다
MAX_PLANES = 10
SUPPORT_PAD = 40     # 외곽선 바깥 이 거리 안의 inlier 까지 그 외곽선의 근거로 센다
MIN_SUPPORT = 4
MAX_AREA_RATIO = 30  # 옮긴 외곽선 넓이가 원래의 1/30 ~ 30배를 벗어나면 잘못된 평면으로 본다
                     # (W1026_1 먼 배경에 찍힌 W1026_2 홀드는 넓이가 1/10 이하로 줄어든다)
IOU_MATCH = 0.3      # 이 이상이면 같은 홀드
IOU_REVIEW = 0.15    # IOU_REVIEW ~ IOU_MATCH 는 눈으로 확인할 후보
VIS_SCALE = 0.25     # 짝 그림 해상도 (원본 기준)


def load_reps():
    rv = json.load(open(os.path.join(SRC, "field_1026_reviewed.json"), encoding="utf-8"))
    reps = []
    for im in rv["images"]:
        _, group, name = im["file_name"].split("/")
        anns = []
        for a in rv["annotations"]:
            if a["image_id"] != im["id"]:
                continue
            seg = np.array(a["segmentation"][0], dtype=np.float32).reshape(-1, 2) * SCALE
            anns.append({"id": a["id"], "type": a["attributes"]["hold_type"], "poly": seg})
        reps.append({"name": name, "group": group, "wall": im["wall"], "split": SPLIT[im["wall"]],
                     "path": os.path.join(SRC, f"{group} (1)", name), "anns": anns})
    return reps


def detectors():
    """SIFT 는 정면끼리, ASIFT 는 비스듬한 사진끼리 잘 맞춘다. 서로 놓치는 짝이 달라서 둘 다 쓴다."""
    return {"sift": cv2.SIFT_create(nfeatures=30000, contrastThreshold=CONTRAST),
            "asift": cv2.AffineFeature_create(cv2.SIFT_create(nfeatures=8000, contrastThreshold=CONTRAST), maxTilt=5)}


def features(rep, dets):
    with Image.open(rep["path"]) as im:
        im = im.convert("RGB")
        im = im.resize((int(im.width * SCALE), int(im.height * SCALE)))
    rep["rgb"] = im
    gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    rep["feat"] = {}
    for name, det in dets.items():
        kp, des = det.detectAndCompute(gray, None)
        rep["feat"][name] = (np.float32([k.pt for k in kp]), des)


def find_planes(fa, fb, flann):
    """a -> b 호모그래피를 근거가 많은 순서로 여러 개 찾는다. [(H, a쪽 inlier 점들)]"""
    pairs = flann.knnMatch(fa[1], fb[1], k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < RATIO * n.distance]
    src = fa[0][[m.queryIdx for m in good]]
    dst = fb[0][[m.trainIdx for m in good]]
    planes = []
    while len(src) >= MIN_INLIERS and len(planes) < MAX_PLANES:
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX, maxIters=5000)
        if H is None:
            break
        inl = mask.ravel().astype(bool)
        if inl.sum() < MIN_INLIERS:
            break
        planes.append((H, src[inl]))
        src, dst = src[~inl], dst[~inl]
    return planes


def support(poly, pts):
    x0, y0 = poly.min(0) - SUPPORT_PAD
    x1, y1 = poly.max(0) + SUPPORT_PAD
    near = pts[(pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
    contour = poly.reshape(-1, 1, 2)
    return sum(cv2.pointPolygonTest(contour, (float(x), float(y)), True) >= -SUPPORT_PAD for x, y in near)


def iou(p, q):
    lo = np.floor(np.minimum(p.min(0), q.min(0))).astype(int)
    hi = np.ceil(np.maximum(p.max(0), q.max(0))).astype(int)
    w, h = hi - lo + 1
    if w * h > 4_000_000:          # 옮긴 외곽선이 터무니없이 커진 경우
        return 0.0
    m1 = np.zeros((h, w), np.uint8)
    m2 = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m1, [np.round(p - lo).astype(np.int32)], 1)
    cv2.fillPoly(m2, [np.round(q - lo).astype(np.int32)], 1)
    union = np.count_nonzero(m1 | m2)
    return np.count_nonzero(m1 & m2) / union if union else 0.0


def candidates(a, b, planes):
    """a 의 외곽선을 b 로 옮겨 겹치는 후보를 모은다. {(a_idx, b_idx): (iou, support)}"""
    out = {}
    bw, bh = b["rgb"].size
    for i, ann in enumerate(a["anns"]):
        best = max(((support(ann["poly"], pts), H) for H, pts in planes), key=lambda t: t[0], default=(0, None))
        if best[0] < MIN_SUPPORT:
            continue
        moved = cv2.perspectiveTransform(ann["poly"].reshape(-1, 1, 2), best[1]).reshape(-1, 2)
        cx, cy = moved.mean(0)
        if not (0 <= cx < bw and 0 <= cy < bh):
            continue
        ratio = abs(cv2.contourArea(moved)) / max(abs(cv2.contourArea(ann["poly"])), 1e-6)
        if not 1 / MAX_AREA_RATIO <= ratio <= MAX_AREA_RATIO:
            continue
        for j, other in enumerate(b["anns"]):
            if (other["poly"].max(0) < moved.min(0)).any() or (other["poly"].min(0) > moved.max(0)).any():
                continue
            v = iou(moved, other["poly"])
            if v >= IOU_REVIEW:
                out[(i, j)] = (v, best[0])
    return out


def match_pair(a, b, flann):
    cand, inliers = {}, {}
    for name in a["feat"]:
        fwd = find_planes(a["feat"][name], b["feat"][name], flann)
        bwd = find_planes(b["feat"][name], a["feat"][name], flann)
        inliers[name] = [len(p[1]) for p in fwd]
        found = candidates(a, b, fwd)
        found.update({(i, j): v for (j, i), v in candidates(b, a, bwd).items()
                      if v[0] > found.get((i, j), (0, 0))[0]})
        for k, v in found.items():
            if v[0] > cand.get(k, (0, 0))[0]:
                cand[k] = v
    used_a, used_b, matches, review = set(), set(), [], []
    for (i, j), (v, sup) in sorted(cand.items(), key=lambda kv: -kv[1][0]):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        (matches if v >= IOU_MATCH else review).append((i, j, v, sup))
    return inliers, matches, review


def draw_pair(a, b, matches, review, path):
    font = ImageFont.load_default(size=16)
    tiles = []
    for side, rep in enumerate((a, b)):
        k = VIS_SCALE / SCALE
        im = rep["rgb"].resize((int(rep["rgb"].width * k), int(rep["rgb"].height * k)))
        d = ImageDraw.Draw(im)
        for n, (i, j, v, _) in enumerate(matches + review, 1):
            ann = rep["anns"][(i, j)[side]]
            xy = [tuple(p) for p in ann["poly"] * k]
            ok = n <= len(matches)
            color = tuple(int(c) for c in np.random.default_rng(n).integers(60, 256, 3)) if ok else (255, 255, 255)
            d.line(xy + [xy[0]], fill=color, width=3 if ok else 2)
            cx, cy = (ann["poly"] * k).mean(0)
            label = str(n) if ok else f"{n}?"
            d.rectangle([cx - 2, cy - 2, cx + 10 * len(label), cy + 18], fill="black")
            d.text((cx, cy), label, fill=color, font=font)
        d.rectangle([0, 0, 330, 22], fill="black")
        d.text((4, 3), f"{rep['split']} {rep['wall']} {rep['name']}", fill="yellow", font=font)
        tiles.append(im)
    sheet = Image.new("RGB", (tiles[0].width + tiles[1].width, max(t.height for t in tiles)), "white")
    sheet.paste(tiles[0], (0, 0))
    sheet.paste(tiles[1], (tiles[0].width, 0))
    sheet.save(path, quality=88)


def main():
    os.makedirs(os.path.join(OUT, "pairs"), exist_ok=True)
    reps = load_reps()
    dets = detectors()
    for r in reps:
        features(r, dets)
        counts = {k: len(v[0]) for k, v in r["feat"].items()}
        print(f"{r['split']:4s} {r['wall']} {r['name']}: 외곽선 {len(r['anns'])}, 특징점 {counts}")
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})

    parent = {(r["name"], ann["id"]): (r["name"], ann["id"]) for r in reps for ann in r["anns"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows = []
    for a, b in itertools.combinations(reps, 2):
        planes, matches, review = match_pair(a, b, flann)
        print(f"{a['name']} - {b['name']}: 평면 inlier {planes}, 같은 홀드 {len(matches)}, 확인 후보 {len(review)}")
        for n, (i, j, v, sup) in enumerate(matches + review, 1):
            ka, kb = a["anns"][i], b["anns"][j]
            status = "match" if n <= len(matches) else "review"
            rows.append({"pair_no": n, "status": status, "image_a": a["name"], "ann_a": ka["id"], "type_a": ka["type"],
                         "split_a": a["split"], "image_b": b["name"], "ann_b": kb["id"], "type_b": kb["type"],
                         "split_b": b["split"], "iou": round(v, 3), "support": sup})
            if status == "match":
                parent[find((a["name"], ka["id"]))] = find((b["name"], kb["id"]))
        if matches or review:
            draw_pair(a, b, matches, review,
                      os.path.join(OUT, "pairs", f"{a['name'][:-4]}__{b['name'][:-4]}.jpg"))

    with open(os.path.join(OUT, "pair_matches.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = {}
    for r in reps:
        for ann in r["anns"]:
            groups.setdefault(find((r["name"], ann["id"])), []).append((r, ann))
    out = []
    for pid, (root, members) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0])), 1):
        splits = sorted({r["split"] for r, _ in members})
        types = sorted({ann["type"] for _, ann in members})
        for r, ann in members:
            out.append({"phys_id": pid, "image": r["name"], "ann_id": ann["id"], "wall": r["wall"], "split": r["split"],
                        "hold_type": ann["type"], "n_photos": len(members), "group_splits": "+".join(splits),
                        "group_types": "+".join(types)})
    with open(os.path.join(OUT, "physical_holds.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    multi = [m for m in groups.values() if len(m) > 1]
    cross = [m for m in multi if len({r["split"] for r, _ in m}) > 1]
    mixed = [m for m in multi if len({ann["type"] for _, ann in m}) > 1]
    print(f"외곽선 {len(out)}개 -> 실물 홀드 {len(groups)}개 (여러 사진에 나온 것 {len(multi)}개)")
    print(f"테스트·개발에 걸친 홀드 {len(cross)}개, 사진마다 종류가 다른 홀드 {len(mixed)}개")


if __name__ == "__main__":
    main()
