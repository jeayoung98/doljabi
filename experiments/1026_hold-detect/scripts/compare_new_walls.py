"""새 벽 11장(new_walls_11)으로 홀드 검출 모델 비교 (11/20). 유진 모델 3개와 효정(climb-exp) 모델 2개를 같은 사진·같은 채점으로.

사진·라벨: 서버 ~/hold/detect_v3/all/{images,labels} (YOLO 외곽선, 0 hold(다운홀드 포함) / 1 volume / 2 tape).
  깃의 ../data/new_walls_11/new_walls_11_coco.json 과 같은 라벨(홀드 946 + 사람 칠 아래 1개 뺌, 볼륨 84, 테이프 194).
채점: climb-exp holdeval_score 와 같음. 외곽선 IoU 0.5 이상이면 맞음(1:1), 홀드·볼륨 재현율, 작은 홀드(하위 1/3) 재현율,
  정밀도(테이프 예측은 뺌). 테이프는 테이프 클래스가 있는 모델만 따로 같은 방식으로 잼.
겹침: 효정 파인튜닝 사진(~/dolj/holdft_kit, 30장)과 같은 벽인지 SIFT 대응점(비율 검정 0.75 뒤 RANSAC 내점)으로 봄. 483 에서
  036 사진이 학습 사진과 같은 벽일 때 155 개였다.
실행: 서버 climb-exp 환경, GPU 3 만 (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3, device="3"). 11/20 첫 실행은 device="0" 이라 ultralytics 가 GPU 0 에서 돌렸다(추론 1~2분). 같은 숫자를 finetune_new_walls.py 가 GPU 3 에서 다시 냄
"""
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

H = Path.home()
sys.path.insert(0, str(H / "dolj/climb-exp-nm/scripts"))
import holdeval_score as HS  # noqa: E402
from holdft_kit import mask_polygons  # noqa: E402
from ultralytics import YOLO  # noqa: E402

IMG = H / "hold/detect_v3/all/images"
LBL = H / "hold/detect_v3/all/labels"
MODELS = [
    ("유진 공개만 1280 학습", H / "hold/runs/detect_v1_1280/weights/best.pt", 1280),
    ("유진 공개+탑 벽 640 학습", H / "hold/best_tower_640.pt", 1280),
    ("유진 공개+번호표 벽 640 학습", H / "hold/best_number_640.pt", 1280),
    ("효정 공개(ClimbInst)만", H / "dolj/climb-exp-nm/runs/holdseg/climbinst_x2048/weights/best.pt", 2048),
    ("효정 파인튜닝(우리 사진 30장)", H / "dolj/climb-exp-nm/runs/holdseg/finetune_ours/weights/best.pt", 2048),
]


def labels_of(stem, h, w):
    out = []
    for line in (LBL / f"{stem}.txt").read_text().split("\n"):
        v = line.split()
        if len(v) < 7:
            continue
        P = np.array(v[1:], float).reshape(-1, 2) * [w, h]
        out.append(({"0": "hold", "1": "volume", "2": "tape"}[v[0]], HS.Shape(P, h, w)))
    return out


def sift_overlap():
    sift = cv2.SIFT_create(4000)
    bf = cv2.BFMatcher()

    def feat(p):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        s = 1200 / max(im.shape)
        im = cv2.resize(im, None, fx=s, fy=s)
        return sift.detectAndCompute(im, None)

    ft = {Path(p).stem: feat(p) for p in sorted(glob.glob(str(H / "dolj/holdft_kit/*.jpg")))}
    res = {}
    for p in sorted(IMG.glob("*.jpg")):
        k1, d1 = feat(p)
        best = (0, None)
        for name, (k2, d2) in ft.items():
            if d1 is None or d2 is None:
                continue
            m = [a for a, b in bf.knnMatch(d1, d2, k=2) if a.distance < 0.75 * b.distance]
            if len(m) < 8:
                continue
            src = np.float32([k1[a.queryIdx].pt for a in m])
            dst = np.float32([k2[a.trainIdx].pt for a in m])
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            n = int(mask.sum()) if mask is not None else 0
            if n > best[0]:
                best = (n, name)
        res[p.stem] = best
    return res


def main():
    ov = sift_overlap()
    print("효정 파인튜닝 사진과 같은 벽인지 (SIFT 내점이 가장 많은 사진)")
    for k, (n, name) in ov.items():
        print(f"  {k:28s} {n:4d}  {name}")
    shared = {k for k, (n, _) in ov.items() if n >= 100}
    print(f"내점 100 이상(같은 벽으로 봄): {sorted(shared)}")
    stems = sorted(p.stem for p in IMG.glob("*.jpg"))
    subsets = {"11장": stems, f"겹치는 벽 뺀 {len(stems) - len(shared)}장": [s for s in stems if s not in shared]}
    for name, wts, imgsz in MODELS:
        model = YOLO(str(wts))
        names = {int(k): v for k, v in model.names.items()}
        tape_ids = {k for k, v in names.items() if "tape" in v.lower()}
        frames, tapes = {}, {}
        for s in stems:
            im = cv2.imread(str(IMG / f"{s}.jpg"))
            h, w = im.shape[:2]
            lab = labels_of(s, h, w)
            r = model.predict(str(IMG / f"{s}.jpg"), conf=0.25, imgsz=imgsz, device="3", retina_masks=True, verbose=False)[0]
            cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
            polys = mask_polygons(r)
            pr = [(c, HS.Shape(p, h, w)) for c, p in zip(cls, polys) if p is not None and len(p) >= 3]
            frames[s] = HS.score([(c, x) for c, x in lab if c != "tape"], [x for c, x in pr if c not in tape_ids])
            if tape_ids:
                tl = [x for c, x in lab if c == "tape"]
                tp = [x for c, x in pr if c in tape_ids]
                m = HS.match(tl, tp)
                tapes[s] = (len(m), len(tl), len(tp))
        print(f"\n[{name}] 넣는 크기 {imgsz}, 클래스 {names}")
        for sub, vs in subsets.items():
            o = HS.summarise({v: frames[v] for v in vs})
            line = (f"  {sub:14s} 홀드 재현율 {o['hold_R'] * 100:.1f}% (작은 홀드 {o['small_R'] * 100:.1f}%), 볼륨 {o['volume_R'] * 100:.1f}%, "
                    f"정밀도 {o['P'] * 100:.1f}%, 맞은 것 IoU {o['IoU']:.2f} (홀드 {o['n_hold']}, 볼륨 {o['n_vol']}, 예측 {o['n_pred']})")
            if tapes:
                a = sum(tapes[v][0] for v in vs); b = sum(tapes[v][1] for v in vs); c = sum(tapes[v][2] for v in vs)
                line += f", 테이프 재현율 {a / b * 100:.1f}% 정밀도 {(a / c * 100 if c else 0):.1f}%"
            print(line)


if __name__ == "__main__":
    main()
