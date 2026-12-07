"""v2(orackgarock_v2) 640x640 콜라주의 조각(320x320) 중 같은 제품 사진을 묶는다 (11/05).

- 콜라주는 벽 사진이 아니라 홀드 제품 사진 4장을 2x2 로 붙인 것이다. 이음선은 모두 가운데(320)다(11/05 1,988장 확인).
- 같은 제품 사진이 여러 콜라주에 평균 4번쯤 다시 나온다. 라벨도 99% 복사본이다.
- 같은 사진 판단: 32x32 컬러 축소 그림의 평균 절대 차이(0~255)가 TILE_SAME 미만이면 같은 사진(좌우 반전 포함).
  - 배경 무늬가 같은 다른 제품은 차이가 대략 7 이상이라 이 기준이면 섞이지 않는다(11/05 그림으로 확인).
  - ResNet 유사도나 dHash 는 배경 무늬에 끌려 다른 제품끼리도 묶는다. 쓰지 말 것.
- 묶음마다 조각 하나만 keep=1 이다. 라벨 파일이 비어 있지 않은 콜라주를 먼저, 그 안에서 사진 경로 순·q0~q3 순으로 처음 것.
  (라벨 없는 콜라주 1장이 먼저 뽑히면 그 묶음 크롭이 통째로 빠진다. 11/05 고침.) make_crop.py 가 keep=1 조각만 자른다.

결과: datasets/_cache/v2_tiles/tiles.csv (image, tile, tile_group, keep, n_copies)
실행: .venv\\Scripts\\python.exe scripts\\v2_collage_tiles.py
"""
import collections
import csv
import glob
import os
import sys

import cv2
import numpy as np
import torch

ROOT = "C:/ssafy/ai/datasets/orackgarock_v2"
OUT = "C:/ssafy/ai/datasets/_cache/v2_tiles"
TILE_SAME = 2.0
TILES = (("q0", 0, 0), ("q1", 320, 0), ("q2", 0, 320), ("q3", 320, 320))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    keys, thumbs, flips, labeled = [], [], [], []
    for split in ("train", "valid", "test"):
        for f in sorted(glob.glob(os.path.join(ROOT, split, "images", "*"))):
            img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if img.shape[:2] != (640, 640):
                continue
            image = f"orackgarock_v2/{split}/{os.path.basename(f)}"       # crops.csv 의 image 와 같은 형식
            lbl = os.path.join(ROOT, split, "labels", os.path.splitext(os.path.basename(f))[0] + ".txt")
            has = os.path.exists(lbl) and any(ln.strip() for ln in open(lbl, encoding="utf-8"))
            for name, x0, y0 in TILES:
                t = cv2.resize(img[y0:y0 + 320, x0:x0 + 320], (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                keys.append((image, name))
                labeled.append(has)
                thumbs.append(t.ravel())
                flips.append(cv2.flip(t, 1).ravel())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.tensor(np.array(thumbs), device=dev)
    XF = torch.tensor(np.array(flips), device=dev)
    n = len(keys)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(0, n, 512):
        a = X[i:i + 512]
        d = torch.minimum(torch.cdist(a, X, p=1), torch.cdist(a, XF, p=1)) / X.shape[1]
        ii, jj = torch.nonzero(d < TILE_SAME, as_tuple=True)
        for x, y in zip((ii + i).tolist(), jj.tolist()):
            if x != y:
                parent[find(x)] = find(y)
    root = [find(i) for i in range(n)]
    size = collections.Counter(root)
    gid, first = {}, set()
    for i in range(n):                                   # keys 는 사진 경로 순, q0~q3 순
        if root[i] not in gid:
            gid[root[i]] = f"t{len(gid):04d}"
    chosen = {}
    for i in sorted(range(n), key=lambda i: (not labeled[i], i)):   # 라벨 있는 콜라주 먼저
        chosen.setdefault(root[i], i)
    first = set(chosen.values())
    with open(os.path.join(OUT, "tiles.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "tile", "tile_group", "keep", "n_copies"])
        for i, (image, name) in enumerate(keys):
            w.writerow([image, name, gid[root[i]], int(i in first), size[root[i]]])
    dist = sorted(collections.Counter(size.values()).items())
    print(f"콜라주 {n // 4}장(라벨 없는 것 {labeled.count(False) // 4}장), 조각 {n}개 -> 서로 다른 제품 사진 {len(gid)}장 (차이 < {TILE_SAME})")
    print("  라벨 없는 콜라주에만 있는 제품 사진:", sum(not labeled[i] for i in first))
    print("  몇 번 나오나 (반복 수, 사진 수):", dist)
    print("결과:", os.path.join(OUT, "tiles.csv"))


if __name__ == "__main__":
    main()
