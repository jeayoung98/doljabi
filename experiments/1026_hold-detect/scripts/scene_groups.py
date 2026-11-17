"""종류 오픈데이터에서 '같은 장면' 사진끼리 잇는다 (11/05). make_crop.py 가 이 결과로 split_group 을 매긴다.

왜: find_duplicates.py 의 중복 묶음(ResNet 유사도 0.97)은 거의 똑같은 사진만 잡는다.
    같은 동영상의 연속 프레임, 같은 벽을 다른 각도로 찍은 사진, 데이터셋끼리 겹친 같은 사진(이름만 다름)을 놓친다.
    이런 사진이 (a)의 훈련셋과 검증셋에 갈라지면 같은 홀드를 다시 맞히는 셈이라 점수가 부풀려진다.

두 가지로 잇는다.
1. 이름 규칙 (reason = name)
   - 화면 녹화: ScreenRecording_날짜-시각 이 같으면 같은 녹화(orack)
   - 동영상 프레임: IMG_0010_MOV-0001, ..._mp4-0003, 이름-0000000 처럼 앞부분이 같으면 같은 동영상
   - climbing-ai: v0_*, vb_* (동영상 2개)
   - v2 원본: 파일 이름의 촬영 날짜(YYYYMMDD)가 같으면 같은 세션
   - 그 밖: Roboflow 꼬리를 뗀 원래 이름이 같으면 같은 사진(데이터셋끼리 겹친 것)
2. SIFT (reason = sift)
   - 사진마다 RootSIFT 1500개(긴 변 1024 로 줄여서). GPU 로 특징점 최근접(유사도 >= 0.90) 표를 세서 사진마다 후보 5장(표 >= 10).
   - 후보 짝을 비율 검사(0.75) + RANSAC 호모그래피(5px)로 확인해 inliers >= INLIERS 면 같은 장면.
   - 11/05 표본 확인: 이름이 다른데 이어진 짝은 대부분 진짜 같은 장면(같은 스프레이월 다른 각도, 데이터셋끼리 같은 사진,
     climbing-ai v0↔vb 같은 벽, v2 5/14↔5/22 같은 탑). 같은 구도의 제품 사진·화면 녹화끼리 잘못 이어진 것도 조금 있다
     (묶음이 커질 뿐 섞이지는 않는다).
- 대상: 종류 라벨이 있는 5개 데이터셋에서 라벨 파일이 비어 있지 않은 사진. v2 640x640 콜라주는 뺀다
  (콜라주는 make_crop 이 통째로 한 묶음으로 둔다. 다른 사진과 겹치지 않음은 11/05 SIFT 로 확인).

결과: datasets/_cache/scene/scene_links.csv (image_a, image_b, reason, inliers). image 는 crops.csv 와 같은 형식.
실행: .venv\\Scripts\\python.exe scripts\\scene_groups.py   (약 2~3분, GPU)
"""
import collections
import csv
import glob
import os
import re
import sys
import time

import cv2
import numpy as np
import torch

DATASETS = "C:/ssafy/ai/datasets"
OPEN = {"v2": "orackgarock_v2", "orack": "orackgarock", "cai": "climbing-ai-dataset",
        "cseg": "climbing-segmentation", "test1": "test-1"}
OUT = "C:/ssafy/ai/datasets/_cache/scene"
INLIERS = 20
NN_SIM, VOTES, TOP = 0.90, 10, 5


def longpath(p):
    return "\\\\?\\" + os.path.abspath(p) if os.name == "nt" else p


def stem(path):
    return re.split(r"_(?:jpg|png|jpeg|webp|JPG|PNG|JPEG)\.rf\.|\.rf\.", os.path.basename(path))[0]


def name_group(src, path):
    s = stem(path)
    m = re.match(r"(ScreenRecording_[\d-]+)", s)
    if m:
        return m.group(1)
    m = re.match(r"(.+_(?:MOV|mov|mp4|MP4))-\d+$", s)
    if m:
        return m.group(1)
    m = re.match(r"(.+)-\d{7}$", s)
    if m:
        return m.group(1)
    if src == "cai":
        return "cai_" + s.split("_")[0]
    if src == "v2":
        m = re.match(r"(\d{8})_\d{6}", s)
        if m:
            return "v2_" + m.group(1)
    return "name:" + re.sub(r"(_c)_jpeg$", r"\1", s)


def list_images():
    out = []
    for src, folder in OPEN.items():
        for split in ("train", "valid", "test"):
            for f in sorted(glob.glob(os.path.join(DATASETS, folder, split, "images", "*"))):
                base = os.path.basename(f)
                lbl = os.path.join(DATASETS, folder, split, "labels", os.path.splitext(base)[0] + ".txt")
                if not os.path.exists(longpath(lbl)) or not any(ln.strip() for ln in open(longpath(lbl), encoding="utf-8")):
                    continue
                out.append((src, f, f"{folder}/{split}/{base}"))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    sift = cv2.SIFT_create(nfeatures=1500)
    keys, names, KP, DES = [], [], [], []
    for src, f, key in list_images():
        g = cv2.imdecode(np.fromfile(longpath(f), np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        h, w = g.shape
        if src == "v2" and (w, h) == (640, 640):
            continue                                          # 콜라주
        k = 1024 / max(h, w)
        if k < 1:
            g = cv2.resize(g, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        kp, des = sift.detectAndCompute(g, None)
        if des is None:
            kp, des = [], np.zeros((0, 128), np.float32)
        des = des.astype(np.float32)
        des /= des.sum(1, keepdims=True) + 1e-7
        keys.append(key)
        names.append(name_group(src, f))
        KP.append(np.array([p.pt for p in kp], np.float32).reshape(-1, 2))
        DES.append(np.sqrt(des))
    n = len(keys)
    print(f"사진 {n}장, 특징 {time.time() - t0:.0f}초", flush=True)

    links = []
    first = {}
    for i in range(n):                                        # 이름 규칙: 묶음의 첫 사진에 잇는다
        if names[i] in first:
            links.append((keys[first[names[i]]], keys[i], "name", ""))
        else:
            first[names[i]] = i

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = torch.from_numpy(np.concatenate(DES)).half().to(dev) if dev == "cuda" else torch.from_numpy(np.concatenate(DES))
    owner = torch.from_numpy(np.concatenate([np.full(len(d), i) for i, d in enumerate(DES)])).to(dev)
    cand, CH = set(), 250000
    for i in range(n):
        if len(DES[i]) < 10:
            continue
        q = torch.from_numpy(DES[i]).to(R.dtype).to(dev)
        bv = torch.full((len(q),), -1.0, device=dev)
        bi = torch.zeros(len(q), dtype=torch.long, device=dev)
        for c0 in range(0, len(R), CH):
            s = q @ R[c0:c0 + CH].T
            s[:, owner[c0:c0 + CH] == i] = -1
            v, ii = s.max(dim=1)
            up = v.float() > bv
            bv = torch.where(up, v.float(), bv)
            bi = torch.where(up, ii + c0, bi)
        o = owner[bi].cpu().numpy()
        ok = (bv >= NN_SIM).cpu().numpy()
        if ok.sum():
            cnt = np.bincount(o[ok], minlength=n)
            for j in np.argsort(-cnt)[:TOP]:
                if cnt[j] >= VOTES:
                    cand.add((min(i, int(j)), max(i, int(j))))
    print(f"SIFT 후보 {len(cand)}쌍, {time.time() - t0:.0f}초", flush=True)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    n_sift = 0
    for i, j in sorted(cand):
        m = bf.knnMatch(DES[i], DES[j], k=2)
        good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
        if len(good) < 8:
            continue
        H, mask = cv2.findHomography(KP[i][[g.queryIdx for g in good]], KP[j][[g.trainIdx for g in good]],
                                     cv2.RANSAC, 5.0)
        inl = int(mask.sum()) if mask is not None else 0
        if inl >= INLIERS:
            links.append((keys[i], keys[j], "sift", inl))
            n_sift += 1
    with open(os.path.join(OUT, "scene_links.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["image_a", "image_b", "reason", "inliers"])
        w.writerows(links)
    c = collections.Counter(names)
    print(f"이름 규칙 묶음 {len(c)}개(2장 이상 {sum(v > 1 for v in c.values())}개), SIFT 짝 {n_sift}쌍 (inliers >= {INLIERS})")
    print(f"결과: {os.path.join(OUT, 'scene_links.csv')} ({len(links)}줄), {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
