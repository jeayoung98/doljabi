"""13단계: 영상마다 홀드 맵 만들기 (11/10)

- 사람 라벨 (X-AnyLabeling 검토 끝): ../1026_hold-detect/data/new_walls_11/new_walls_11_coco.json (COCO, 검토 끝 11장만 들어 있음.
  원래 쓴 파일은 검토 안 된 4장까지 15장이 든 벽라벨_xal검토_1110.json이고, 그중 11장 라벨과 똑같음)
  - checked == true 11장만. 원본 프레임 좌표 = 빈 벽 사진 좌표 (크기 같고 어긋남 2px 안, 11/10 확인)
  - category 1 hold / 2 volume / 3 tape. hold_type == downhold 는 뺌 (내려오기용이라 다음 동작 예측에 쓰면 안 됨, 11/10)
  - 같은 시점(out/wall_groups/벽_묶음.csv 같은시점) 영상에는 빈 벽 사진끼리 SIFT 호모그래피로 옮겨 씀 → 사람 라벨 16개 영상
- 나머지 영상: 예전 공개 데이터 모델 결과 out/hold_v1/640/<영상>.npz (cls 0 hold, 1 volume). 다운홀드 구분 못 함
- 색: 빈 벽 사진에서 외곽선 안 픽셀의 Lab 가운데 값 (L 0~100, a·b)
- 테이프는 후보가 아니라 따로 저장만 (start/top)

결과: out/hold_maps/maps.pkl  {영상: dict(src, kind(0 홀드 1 볼륨), center(n,2), size(n,) √넓이 px, lab(n,3), poly(list), tape)}
      out/hold_maps/maps_log.csv
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\build_hold_maps.py
"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABEL = ROOT.parent / "1026_hold-detect" / "data" / "new_walls_11" / "new_walls_11_coco.json"
WALL = ROOT / "out" / "wall"
MODEL = ROOT / "out" / "hold_v1" / "640"
OUT = ROOT / "out" / "hold_maps"


def read(path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flag)


def lab_of(img_lab, poly):
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 1
    h, w = img_lab.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return np.full(3, np.nan, np.float32)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    px = img_lab[y0:y1, x0:x1][m > 0]
    return np.median(px, 0).astype(np.float32) if len(px) else np.full(3, np.nan, np.float32)


def finish(stem, src, kinds, polys, tape):
    img = read(WALL / f"{stem}.jpg").astype(np.float32) / 255
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    center = np.array([p.mean(0) for p in polys], np.float32).reshape(-1, 2)
    size = np.array([np.sqrt(max(abs(cv2.contourArea(p.astype(np.float32))), 1.0)) for p in polys], np.float32)
    lab = np.stack([lab_of(img_lab, p) for p in polys]) if polys else np.zeros((0, 3), np.float32)
    return dict(src=src, kind=np.array(kinds, np.int8), center=center, size=size, lab=lab, poly=polys, tape=tape)


def homography(a, b):
    ga, gb = read(WALL / f"{a}.jpg", cv2.IMREAD_GRAYSCALE), read(WALL / f"{b}.jpg", cv2.IMREAD_GRAYSCALE)
    s = 1000 / max(ga.shape)
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(cv2.resize(ga, None, fx=s, fy=s), None)
    kb, db = sift.detectAndCompute(cv2.resize(gb, None, fx=s, fy=s), None)
    m = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    H, inl = cv2.findHomography(np.float32([ka[g.queryIdx].pt for g in m]) / s,
                                np.float32([kb[g.trainIdx].pt for g in m]) / s, cv2.RANSAC, 5.0)
    return H, int(inl.sum())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    groups = pd.read_csv(ROOT / "out" / "wall_groups" / "벽_묶음.csv")
    coco = json.load(open(LABEL, encoding="utf-8"))
    anns = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    maps, log = {}, []
    human = {}
    for im in coco["images"]:
        if not im.get("checked"):
            continue
        stem = Path(str(im.get("src_video") or im["file_name"].rsplit("_f", 1)[0])).stem
        kinds, polys, tape, n_down = [], [], [], 0
        for a in anns.get(im["id"], []):
            att = a.get("attributes") or {}
            poly = np.array(a["segmentation"][0], np.float32).reshape(-1, 2)
            if a["category_id"] == 3:
                tape.append((att.get("tape_role", ""), poly.mean(0)))
                continue
            if a["category_id"] not in (1, 2):
                continue
            if a["category_id"] == 1 and (att.get("hold_type") == "downhold" or att.get("downhold")):
                n_down += 1
                continue
            kinds.append(0 if a["category_id"] == 1 else 1)
            polys.append(poly)
        human[stem] = (kinds, polys, tape)
        maps[stem] = finish(stem, "사람", kinds, polys, tape)
        log.append(dict(영상=stem, 출처="사람", 홀드=kinds.count(0), 볼륨=kinds.count(1), 다운홀드뺌=n_down, 테이프=len(tape)))
    for stem, (kinds, polys, tape) in human.items():
        view = groups.loc[groups.영상 == stem, "같은시점"]
        if not len(view):
            continue
        for other in groups.loc[(groups.같은시점 == view.iloc[0]) & (groups.영상 != stem), "영상"]:
            H, n_in = homography(stem, other)
            moved = [cv2.perspectiveTransform(p.reshape(-1, 1, 2), H).reshape(-1, 2) for p in polys]
            tp = [(r, cv2.perspectiveTransform(c.reshape(1, 1, 2).astype(np.float32), H).reshape(2)) for r, c in tape]
            maps[other] = finish(other, f"사람(옮김:{stem})", kinds, moved, tp)
            shift = float(np.linalg.norm(np.concatenate(moved) - np.concatenate(polys), axis=1).mean())
            log.append(dict(영상=other, 출처=f"사람 옮김 ({stem})", 홀드=kinds.count(0), 볼륨=kinds.count(1),
                            옮긴점수=n_in, 평균이동px=round(shift, 1)))
    for stem in groups.영상:
        if stem in maps:
            continue
        z = np.load(MODEL / f"{stem}.npz")
        cut = np.cumsum(z["poly_len"])[:-1]
        polys = [p.astype(np.float32) for p in np.split(z["poly"], cut)] if len(z["poly_len"]) else []
        kinds = [int(c) for c in z["cls"]]
        maps[stem] = finish(stem, "모델", kinds, polys, [])
        log.append(dict(영상=stem, 출처="모델(예전 공개 데이터)", 홀드=kinds.count(0), 볼륨=kinds.count(1)))
    with open(OUT / "maps.pkl", "wb") as fh:
        pickle.dump(maps, fh)
    L = pd.DataFrame(log)
    L.to_csv(OUT / "maps_log.csv", index=False, encoding="utf-8-sig")
    print(L.groupby(L.출처.str[:2]).agg(영상=("영상", "size"), 홀드=("홀드", "median"), 볼륨=("볼륨", "median")))
    print(L[L.출처.str.contains("옮김")].to_string(index=False))
    bad = [s for s, m in maps.items() if np.isnan(m["lab"]).any()]
    print("색을 못 낸 홀드가 있는 영상", len(bad), bad[:5])


if __name__ == "__main__":
    main()
