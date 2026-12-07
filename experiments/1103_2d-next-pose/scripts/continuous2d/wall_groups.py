"""같은 벽 묶기 (11/05) — 홀드 라벨을 나눠 쓰고, 홀드 모델 학습·채점을 벽 단위로 나누려고

- 대상: 동작 모델에 쓰는 영상(정면, 학습검증 + 평가A)의 빈 벽 사진 out/wall/<영상>.jpg
- 방법: 긴 변 1000px로 줄여 SIFT 특징점 → 모든 짝을 맞춰(비율 0.75) RANSAC 호모그래피 → 맞는 점 수(inlier)
  - 같은 벽: inlier 40 이상 + 한 사진을 다른 사진으로 옮겼을 때 20% 넘게 겹침 → 이어진 것끼리 묶음
    (아무 사진끼리는 inlier 가운데 6, 95%가 14 이하. 겹침 20% 미만인 짝은 벽 무늬가 반복돼 잘못 맞은 것이 많아 뺌)
  - 같은 시점: inlier 80 이상 + 겹침 80% 이상 + 네 모서리가 평균 긴 변의 6% 미만으로 움직임 = 카메라가 거의 같은 자리
- ⚠️ 같은 벽이어도 세팅이 바뀌면 홀드는 다름 (5월·9월 영상이 벽·볼륨으로 묶인 예). 홀드 라벨을 옮겨 쓰는 건 같은 날·같은 시점일 때만

결과: out/wall_groups/
  벽_묶음.csv    영상, 같은벽, 같은벽_장수, 같은시점, 같은시점_장수, 나눔, 날짜그룹
  짝비교.csv     모든 짝의 good(비율 통과), inlier, ratio, overlap(겹침), move(모서리 이동, 긴 변 비율)
  묶음그림/      2장 이상 묶인 같은 벽마다 작은 그림 모음
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\wall_groups.py  (16개 동시, 3분쯤)
"""
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WALL = ROOT / "out" / "wall"
OUT = ROOT / "out" / "wall_groups"
LONG = 1000
SAME_WALL = dict(inlier=40, overlap=0.2)
SAME_VIEW = dict(inlier=80, overlap=0.8, move=0.06)
FEAT = {}


def read(path, flag):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flag)


def load(stem):
    img = read(WALL / f"{stem}.jpg", cv2.IMREAD_GRAYSCALE)
    s = LONG / max(img.shape)
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    kp, des = cv2.SIFT_create(nfeatures=3000).detectAndCompute(img, None)
    return stem, img.shape, np.float32([k.pt for k in kp]), des


def init(feat):
    global FEAT
    FEAT = feat


def match(pair):
    a, b = pair
    (sa, pa, da), (sb, pb, db) = FEAT[a], FEAT[b]
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        return a, b, 0, 0, 0.0, 0.0, 9.9
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return a, b, len(good), 0, 0.0, 0.0, 9.9
    src, dst = pa[[g.queryIdx for g in good]], pb[[g.trainIdx for g in good]]
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    n_in = int(inl.sum()) if inl is not None else 0
    if H is None or n_in < 8:
        return a, b, len(good), n_in, 0.0, 0.0, 9.9
    h, w = sa
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, H).reshape(-1, 2).astype(np.float32)
    hb, wb = sb
    rect = np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]])
    try:
        inter, _ = cv2.intersectConvexConvex(proj, rect)
    except cv2.error:
        inter = 0.0
    area = abs(cv2.contourArea(proj)) if cv2.isContourConvex(proj.reshape(-1, 1, 2)) else 0.0
    ov = inter / min(area, wb * hb) if area > 0 else 0.0
    move = float(np.linalg.norm(proj - corners.reshape(-1, 2), axis=1).mean() / LONG)
    return a, b, len(good), n_in, n_in / len(good), float(ov), move


def components(stems, edges):
    par = {s: s for s in stems}

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in edges:
        par[f(a)] = f(b)
    root = pd.Series({s: f(s) for s in stems})
    order = root.value_counts().index  # 큰 묶음부터 번호
    num = {r: i + 1 for i, r in enumerate(order)}
    return root.map(num)


def sheet(stems, path, h=220):
    ims = []
    for s in stems:
        im = read(WALL / f"{s}.jpg", cv2.IMREAD_COLOR)
        im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        cv2.putText(im, s[-18:], (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        ims.append(im)
    rows, row, wsum = [], [], 0
    for im in ims:
        if wsum + im.shape[1] > 1800 and row:
            rows.append(row)
            row, wsum = [], 0
        row.append(im)
        wsum += im.shape[1]
    rows.append(row)
    W = max(sum(i.shape[1] for i in r) for r in rows)
    img = np.vstack([np.hstack(r + [np.zeros((h, W - sum(i.shape[1] for i in r), 3), np.uint8)]) for r in rows])
    cv2.imencode(".jpg", img)[1].tofile(str(path))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    (OUT / "묶음그림").mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(ROOT / "out/windows/windows.csv", usecols=["영상", "split", "view"]).drop_duplicates("영상")
    use = w[(w.view == "정면") & (w.split.str.startswith("학습검증") | (w.split == "평가A"))]
    stem2split = {Path(v).stem: s for v, s in zip(use.영상, use.split)}
    stems = sorted(s for s in stem2split if (WALL / f"{s}.jpg").exists())
    missing = sorted(set(stem2split) - set(stems))
    print(f"벽 사진 {len(stems)}장, 없음 {missing}", flush=True)
    with Pool(16) as p:
        feat = {s: (shape, pts, des) for s, shape, pts, des in p.map(load, stems)}
    with Pool(16, initializer=init, initargs=(feat,)) as p:
        res = p.map(match, list(combinations(stems, 2)), chunksize=50)
    df = pd.DataFrame(res, columns=["a", "b", "good", "inlier", "ratio", "overlap", "move"])
    df.to_csv(OUT / "짝비교.csv", index=False, encoding="utf-8-sig")
    wall_e = df[(df.inlier >= SAME_WALL["inlier"]) & (df.overlap >= SAME_WALL["overlap"])][["a", "b"]].values
    view_e = df[(df.inlier >= SAME_VIEW["inlier"]) & (df.overlap >= SAME_VIEW["overlap"])
                & (df.move < SAME_VIEW["move"])][["a", "b"]].values
    nb = pd.read_csv(ROOT / "나눔표.csv")
    f2g = {Path(f.strip()).stem: g for g, fs in zip(nb.group, nb.files) for f in str(fs).split(",")}
    t = pd.DataFrame({"영상": stems})
    t["같은벽"] = components(stems, wall_e).loc[stems].values
    t["같은시점"] = components(stems, view_e).loc[stems].values
    t["같은벽_장수"] = t.groupby("같은벽").영상.transform("size")
    t["같은시점_장수"] = t.groupby("같은시점").영상.transform("size")
    t["나눔"] = t.영상.map(stem2split)
    t["날짜그룹"] = t.영상.map(f2g)
    t = t.sort_values(["같은벽", "같은시점", "영상"])[["영상", "같은벽", "같은벽_장수", "같은시점", "같은시점_장수", "나눔", "날짜그룹"]]
    t.to_csv(OUT / "벽_묶음.csv", index=False, encoding="utf-8-sig")
    for k, g in t[t.같은벽_장수 > 1].groupby("같은벽"):
        sheet(list(g.영상), OUT / "묶음그림" / f"같은벽{k:02d}_{len(g)}장.jpg")
    nw, nv = t.같은벽.nunique(), t.같은시점.nunique()
    print(f"같은 벽 묶음 {nw}개 (혼자 {(t.drop_duplicates('같은벽').같은벽_장수 == 1).sum()}), 같은 시점 {nv}개")
    for k, g in t[t.같은벽_장수 > 1].groupby("같은벽"):
        print(f"같은벽 {k:02d} ({len(g)}장): 나눔 {g.나눔.value_counts().to_dict()} | 날짜그룹 {g.날짜그룹.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
