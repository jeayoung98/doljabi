"""종류 오픈데이터에서 '데이터셋끼리 겹친 같은 사진'을 찾는다 (11/05). make_crop.py 가 이 결과로 중복 크롭에 drop 을 표시한다.

- 후보: 서로 다른 데이터셋의 사진 짝 중
  - scene_groups.py 의 SIFT 짝,
  - 같은 원래 이름(이름 규칙 묶음 중 6장 이하. 동영상·녹화처럼 큰 묶음은 같은 사진이 아니라 뺀다),
  - find_duplicates.py type 의 사진 전체끼리 유사도 >= 0.97 짝.
- 확인: SIFT(2000개, 긴 변 1024) + 비율 검사 0.75 + RANSAC 호모그래피(4px).
  inliers >= 50, 원근 항이 거의 0(다른 각도 사진이 아님), 겹쳐 본 밝기 차이 평균 <= 20, 겹친 넓이 >= 50% 면 같은 사진.
- 11/05 결과: cseg-orack 120, cseg-test1 62, orack-test1 60, orack-v2 25쌍.
  - orack·cseg·test1 끼리는 6종 라벨이 거의 같은 복사본이다(87~99% 같음, 다른 건 Edge·ledge↔Down Pull).
  - orack-v2 는 v2 쪽 이름이 클래스 번호 그대로 한 칸 밀려 있다(v2 이름표에 Edge 가 없음). orack 이름이 맞다.

결과: datasets/_cache/scene/same_photos.csv (image_a, image_b, inliers, diff). image 는 crops.csv 와 같은 형식.
실행: .venv\\Scripts\\python.exe scripts\\same_photos.py   (scene_groups.py, find_duplicates.py type 다음)
"""
import collections
import csv
import itertools
import os
import sys

import cv2
import numpy as np

DATASETS = "C:/ssafy/ai/datasets"
FOLDER = {"orackgarock_v2": "v2", "orackgarock": "orack", "climbing-ai-dataset": "cai",
          "climbing-segmentation": "cseg", "test-1": "test1"}
SCENE = "C:/ssafy/ai/datasets/_cache/scene/scene_links.csv"
PAIRS = "C:/ssafy/ai/datasets/_cache/dedup_type/pairs.csv"
OUT = "C:/ssafy/ai/datasets/_cache/scene/same_photos.csv"
MIN_INLIERS, MAX_PERSP, MAX_DIFF, MIN_OVERLAP = 50, 2e-4, 20.0, 0.5


def longpath(p):
    return "\\\\?\\" + os.path.abspath(p) if os.name == "nt" else p


def src(key):
    return FOLDER[key.split("/")[0]]


def candidates():
    cand, par = set(), {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    with open(SCENE, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["reason"] == "sift":
                cand.add(tuple(sorted((r["image_a"], r["image_b"]))))
            else:
                par[find(r["image_a"])] = find(r["image_b"])
    groups = collections.defaultdict(list)
    for k in list(par):
        groups[find(k)].append(k)
    for m in groups.values():
        if len(m) <= 6:
            cand.update(tuple(sorted(p)) for p in itertools.combinations(m, 2))
    back = {v: k for k, v in FOLDER.items()}
    with open(PAIRS, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if float(r["sim"]) >= 0.97 and r["kind_a"] == r["kind_b"] == "whole":
                a = f"{back[r['src_a']]}/{r['split_a']}/{r['file_a']}"
                b = f"{back[r['src_b']]}/{r['split_b']}/{r['file_b']}"
                cand.add(tuple(sorted((a, b))))
    return sorted((a, b) for a, b in cand if src(a) != src(b))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cand = candidates()
    print("서로 다른 데이터셋 후보 짝", len(cand), flush=True)
    sift = cv2.SIFT_create(nfeatures=2000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    cache = {}

    def feat(k):
        if k not in cache:
            d, sp, f = k.split("/")
            p = os.path.join(DATASETS, d, sp, "images", f)
            if not os.path.exists(longpath(p)):
                cache[k] = None
                return None
            g = cv2.imdecode(np.fromfile(longpath(p), np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            h, w = g.shape
            s = min(1.0, 1024 / max(h, w))
            if s < 1:
                g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            kp, des = sift.detectAndCompute(g, None)
            cache[k] = (g, np.array([p.pt for p in kp], np.float32), des)
        return cache[k]
    out = []
    for a, b in cand:
        fa, fb = feat(a), feat(b)
        if fa is None or fb is None or fa[2] is None or fb[2] is None:
            continue
        ga, ka, da = fa
        gb, kb, db = fb
        good = [x for x, y in (t for t in bf.knnMatch(da, db, k=2) if len(t) == 2) if x.distance < 0.75 * y.distance]
        if len(good) < MIN_INLIERS:
            continue
        H, mask = cv2.findHomography(ka[[g.queryIdx for g in good]], kb[[g.trainIdx for g in good]], cv2.RANSAC, 4.0)
        if H is None or mask.sum() < MIN_INLIERS:
            continue
        Hn = H / H[2, 2]
        if abs(Hn[2, 0]) > MAX_PERSP or abs(Hn[2, 1]) > MAX_PERSP:
            continue
        warp = cv2.warpPerspective(ga, H, (gb.shape[1], gb.shape[0]))
        valid = cv2.warpPerspective(np.full_like(ga, 255), H, (gb.shape[1], gb.shape[0])) > 0
        if valid.mean() < MIN_OVERLAP:
            continue
        diff = float(np.abs(warp.astype(np.float32) - gb.astype(np.float32))[valid].mean())
        if diff > MAX_DIFF:
            continue
        out.append((a, b, int(mask.sum()), round(diff, 1)))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["image_a", "image_b", "inliers", "diff"])
        w.writerows(out)
    print("같은 사진 짝", len(out), dict(collections.Counter(tuple(sorted((src(a), src(b)))) for a, b, _, _ in out)))
    print("결과:", OUT)


if __name__ == "__main__":
    main()
