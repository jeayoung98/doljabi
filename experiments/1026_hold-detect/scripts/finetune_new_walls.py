"""새 벽 11장 5조각 파인튜닝 (11/20). 유진 '공개+탑 벽' 모델(hold/volume/tape)에 새 벽 4조각을 더 학습하고, 남은 1조각 벽에서 잰다.

왜: 새 벽 11장 비교(compare_new_walls.py)에서 홀드는 90% 안팎으로 찾지만 테이프는 0~3% 였다. 우리 벽 사진을 더 넣으면
  처음 보는 벽에서 홀드·볼륨·테이프가 오르는지 본다. 조각은 서버 ~/hold/detect_v3/folds.json(11/10 에 만든 벽 단위 5조각).
학습: yolo11s-seg(탑 벽 모델에서 이어서), 넣는 크기 1280, EP 에폭(기본 40), batch 4, 시드 0, 검증 끔(시험 조각으로 에폭을 고르지
  않으려고 마지막 가중치를 씀). 결과는 /tmp/yujin_nw_1120 (서버 홈에 남기지 않음).
채점: compare_new_walls.py 와 같음(IoU 0.5). 더해서 '사람이 그리거나 고친 라벨만'으로 홀드 재현율을 따로 냄. 새 벽 라벨의 홀드
  947개 중 563개는 예전 유진 640 모델 외곽선을 고치지 않고 둔 것이라, 전체 라벨 재현율은 유진 모델 쪽에 유리할 수 있다.
  라벨별 사람 손 여부는 깃의 new_walls_11_coco.json 의 source·edited 를 YOLO 줄에 가장 가까운 중심으로 맞춘 것(NWH_JSON).
실행: 서버 climb-exp 환경, GPU 3 만 (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3, device="3").
"""
import json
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

SRC = H / "hold/detect_v3/all"
TMP = Path("/tmp/yujin_nw_1120")
IMG = TMP / "data/images"  # 학습 캐시가 서버 홈에 안 생기게 /tmp 로 복사해서 씀
LBL = TMP / "data/labels"
DEV = "3"  # ultralytics 는 device 값으로 CUDA_VISIBLE_DEVICES 를 덮어쓰므로 물리 번호 3 을 그대로 준다 (11/20 device=DEV 이 GPU 0 에 붙었음)
EP = int(os.environ.get("EP", "40"))
HUMAN = json.loads(globals().get("NWH_JSON") or Path(os.environ["NWH"]).read_text())
BASES = [
    ("유진 공개만 1280 학습", H / "hold/runs/detect_v1_1280/weights/best.pt", 1280),
    ("유진 공개+탑 벽", H / "hold/best_tower_640.pt", 1280),
    ("유진 공개+번호표 벽", H / "hold/best_number_640.pt", 1280),
    ("효정 공개(ClimbInst)만", H / "dolj/climb-exp-nm/runs/holdseg/climbinst_x2048/weights/best.pt", 2048),
    ("효정 파인튜닝", H / "dolj/climb-exp-nm/runs/holdseg/finetune_ours/weights/best.pt", 2048),
]


def labels_of(stem, h, w):
    out = []
    flags = HUMAN[stem]
    lines = [ln.split() for ln in (LBL / f"{stem}.txt").read_text().split("\n")]
    lines = [v for v in lines if len(v) >= 7]
    for v, hu in zip(lines, flags):
        P = np.array(v[1:], float).reshape(-1, 2) * [w, h]
        out.append(({"0": "hold", "1": "volume", "2": "tape"}[v[0]], HS.Shape(P, h, w), hu))
    return out


def run(model, stems, imgsz):
    names = {int(k): v for k, v in model.names.items()}
    tape_ids = {k for k, v in names.items() if "tape" in v.lower()}
    fa, fh, tp = {}, {}, {}
    for s in stems:
        im = cv2.imread(str(IMG / f"{s}.jpg"))
        h, w = im.shape[:2]
        lab = labels_of(s, h, w)
        r = model.predict(str(IMG / f"{s}.jpg"), conf=0.25, imgsz=imgsz, device=DEV, retina_masks=True, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
        pr = [(c, HS.Shape(p, h, w)) for c, p in zip(cls, mask_polygons(r)) if p is not None and len(p) >= 3]
        preds = [x for c, x in pr if c not in tape_ids]
        fa[s] = HS.score([(c, x) for c, x, _ in lab if c != "tape"], preds)
        fh[s] = HS.score([(c, x) for c, x, hu in lab if c != "tape" and hu], preds)
        tl = [x for c, x, _ in lab if c == "tape"]
        tpp = [x for c, x in pr if c in tape_ids]
        tp[s] = (len(HS.match(tl, tpp)), len(tl), len(tpp))
    return fa, fh, tp, bool(tape_ids)


def line(name, fa, fh, tp, has_tape, stems):
    a = HS.summarise({v: fa[v] for v in stems})
    b = HS.summarise({v: fh[v] for v in stems})
    s = (f"  {name:24s} 홀드 재현율 {a['hold_R'] * 100:.1f}% (사람 라벨만 {b['hold_R'] * 100:.1f}%), 작은 홀드 {a['small_R'] * 100:.1f}%, "
         f"볼륨 {a['volume_R'] * 100:.1f}%, 정밀도 {a['P'] * 100:.1f}%")
    if has_tape:
        x, y, z = (sum(tp[v][i] for v in stems) for i in range(3))
        s += f", 테이프 재현율 {x / y * 100:.1f}% 정밀도 {(x / z * 100 if z else 0):.1f}%"
    return s


def main():
    import shutil
    TMP.mkdir(exist_ok=True)
    for sub in ("images", "labels"):
        shutil.copytree(SRC / sub, TMP / "data" / sub, dirs_exist_ok=True)
    folds = {k: [Path(x).stem for x in v] for k, v in json.loads((H / "hold/detect_v3/folds.json").read_text()).items()}
    stems = sorted(p.stem for p in IMG.glob("*.jpg"))
    print("== 파인튜닝 전 모델 (11장, 사람 라벨만 재현율 함께)")
    for name, wts, imgsz in BASES:
        fa, fh, tp, ht = run(YOLO(str(wts)), stems, imgsz)
        print(line(name, fa, fh, tp, ht, stems))
    print(f"\n== 탑 벽 모델에 새 벽 4조각 더 학습 → 남은 조각 (에폭 {EP})")
    base = YOLO(str(H / "hold/best_tower_640.pt"))
    B = run(base, stems, 1280)
    FA, FH, TP = {}, {}, {}
    for fk, test in sorted(folds.items()):
        train = [s for f, v in folds.items() if f != fk for s in v]
        d = TMP / fk
        d.mkdir(exist_ok=True)
        (d / "train.txt").write_text("\n".join(str(IMG / f"{s}.jpg") for s in train))
        (d / "data.yaml").write_text(f"train: {d / 'train.txt'}\nval: {d / 'train.txt'}\nnames:\n  0: hold\n  1: volume\n  2: tape\n")
        m = YOLO(str(H / "hold/best_tower_640.pt"))
        m.train(data=str(d / "data.yaml"), epochs=EP, imgsz=1280, batch=4, device=DEV, project=str(TMP), name=f"{fk}_run", exist_ok=True,
                val=False, plots=False, verbose=False, seed=0, workers=2, patience=1000, amp=False)
        ft = YOLO(str(TMP / f"{fk}_run/weights/last.pt"))
        fa, fh, tp, _ = run(ft, test, 1280)
        FA.update(fa); FH.update(fh); TP.update(tp)
        print(f"  {fk}: 시험 {test}")
        print("  " + line("전", B[0], B[1], B[2], True, test))
        print("  " + line("후", fa, fh, tp, True, test))
    print("\n== 5조각 합 (각 벽은 학습에 안 쓴 조각에서 잼)")
    print(line("탑 벽 모델 그대로", B[0], B[1], B[2], True, stems))
    print(line("새 벽 4조각 더 학습", FA, FH, TP, True, stems))


if __name__ == "__main__":
    main()
