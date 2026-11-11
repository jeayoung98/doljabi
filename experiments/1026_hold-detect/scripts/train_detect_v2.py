"""검출(hold / volume / tape) 외곽선 모델 학습: 공개 데이터 + 우리 검증셋(탑·번호표 벽) 사진 (11/06).

데이터: detect_v1(공개, 클래스 0 hold 1 volume) + detect_v2(우리 사진, build_detect_v2.py 로 만듦, 클래스 0·1·2 tape).
- --fold 로 어느 우리 벽을 학습에 넣을지 고른다. 다른 벽은 학습에 안 넣고 평가에만 쓴다(벽 단위로 엇갈려 평가).
  tower  = 탑 벽 32장으로 학습 → 번호표 벽(다른 암장)으로 평가
  number = 번호표 벽 14장으로 학습 → 탑 벽으로 평가
  all    = 46장 모두(마지막 모델. 평가는 테스트셋에서 한 번만)
- 우리 사진은 --repeat 번 반복해서 목록에 넣는다(공개 2,342장에 비해 너무 적어서 비중을 올림). 기본 10.
- 공개 v2 깨진 사진 11장(v2_00140~00148, v2_01750, v2_01751)은 학습·검증 목록에서 뺀다.
- 검증(가장 좋은 epoch 고르기)은 공개 데이터 검증 사진만 쓴다. 평가할 우리 벽으로 고르면 평가가 부풀려진다.
- 사진 목록·data yaml 은 실행할 때 절대 경로로 만든다(서버·로컬 어디서나 같은 파일로 돈다).
폴더: 이 파일 옆에 detect_v1/·detect_v2/ 가 있거나(서버 ~/hold), ../datasets/ 아래에 있어야 한다(로컬).

GPU 확인 장치(11/06): 서버는 여러 팀이 같이 쓴다. 학습 전에 아래가 다 맞아야 시작하고, 하나라도 다르면 GPU 를 건드리기 전에 멈춘다.
  1. 환경 변수 CUDA_VISIBLE_DEVICES 가 --gpu 값(기본 3)과 정확히 같다. 빼먹으면 device=0 이 물리 0번(다른 팀)이 되기 때문.
  2. torch 에 보이는 GPU 가 1장뿐이다.
  3. 그 GPU 의 고유번호(UUID)가 nvidia-smi 의 --gpu 번 GPU 와 같다.
  로컬 노트북에서는 CUDA_VISIBLE_DEVICES=0 을 붙이고 --gpu 0 으로 돌린다.
중간 저장: ultralytics 가 매 epoch 끝에 runs/<이름>/weights/last.pt(이어하기용, 덮어씀)와 best.pt(가장 좋은 것)를 저장하고
  results.csv 에 한 줄씩 쌓는다. 끊기면 같은 명령에 --resume 을 붙여 last.pt 에서 이어 간다(최대 1 epoch 손해).
  같은 이름 폴더가 이미 있는데 --resume 이 없으면 멈춘다(처음부터 다시 돌려 덮어쓰거나 이름이 늘어나는 일 방지).
실행 (서버 터미널, ~/hold 에서):
  CUDA_VISIBLE_DEVICES=3 nohup ~/hold/venv/bin/python train_detect_v2.py --fold tower --imgsz 640 > v2_tower_640.log 2>&1 &
  이어하기: CUDA_VISIBLE_DEVICES=3 nohup ~/hold/venv/bin/python train_detect_v2.py --fold tower --imgsz 640 --resume >> v2_tower_640.log 2>&1 &
  두 개를 같이 돌릴 땐 1분 띄워서 시작(라벨 캐시 detect_v1/train/labels.cache 를 같이 써서).
결과: runs/detect_v2_<fold>_r<repeat>_<imgsz>/weights/best.pt
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BROKEN = {f"v2_{i:05d}.jpg" for i in range(140, 149)} | {"v2_01750.jpg", "v2_01751.jpg"}
WALLS = {"tower": "tower", "number": "number", "all": "all"}


def check_gpu(gpu):
    """우리 GPU 만 쓰는지 확인. 맞지 않으면 학습 전에 멈춘다. torch 가 CUDA 를 처음 여는 곳이 여기다."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != gpu:
        sys.exit(f"[멈춤] CUDA_VISIBLE_DEVICES={cvd!r} (필요: {gpu!r}). 명령 앞에 CUDA_VISIBLE_DEVICES={gpu} 를 붙이세요.")
    import torch
    n = torch.cuda.device_count()
    if n != 1:
        sys.exit(f"[멈춤] torch 에 보이는 GPU 가 {n}장입니다(1장이어야 함).")
    mine = str(torch.cuda.get_device_properties(0).uuid).lower()
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    rows = {r.split(",")[0].strip(): [x.strip() for x in r.split(",")] for r in out.strip().splitlines()}
    if gpu not in rows:
        sys.exit(f"[멈춤] nvidia-smi 에 {gpu}번 GPU 가 없습니다.")
    want = rows[gpu][1].lower().removeprefix("gpu-")
    if mine != want:
        sys.exit(f"[멈춤] torch 가 잡은 GPU({mine})가 nvidia-smi {gpu}번({want})과 다릅니다.")
    print(f"[GPU 확인] 물리 {gpu}번만 사용: {rows[gpu][2]}, UUID {want}, 지금 메모리 {rows[gpu][3]} / {rows[gpu][4]}", flush=True)


def find_root():
    for r in (HERE, HERE.parent / "datasets"):
        if (r / "detect_v1").is_dir() and (r / "detect_v2").is_dir():
            return r
    raise SystemExit("detect_v1/ 과 detect_v2/ 폴더를 못 찾음")


def imgs(d):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def make_lists(root, fold, repeat):
    lst = root / "detect_v2" / "lists"
    lst.mkdir(exist_ok=True)
    ours = imgs(root / "detect_v2" / WALLS[fold] / "images")
    open_tr = [p for p in imgs(root / "detect_v1" / "train" / "images") if p.name not in BROKEN]
    open_va = [p for p in imgs(root / "detect_v1" / "valid" / "images") if p.name not in BROKEN]
    # 같은 사진을 여러 번 적으면 그대로 여러 번 쓴다(11/06 로컬 확인: tower r10 = 32x10 + 2342 = 2662장).
    # ultralytics 가 목록을 정렬해서 라벨 캐시는 detect_v1/train/labels.cache 하나를 같이 쓴다 → 여러 개 돌릴 땐 1분씩 띄워서 시작.
    tr = lst / f"train_{fold}_r{repeat}.txt"
    tr.write_text("\n".join(p.as_posix() for p in ours * repeat + open_tr) + "\n")
    va = lst / "valid_open.txt"
    va.write_text("\n".join(p.as_posix() for p in open_va) + "\n")
    y = lst / f"data_{fold}_r{repeat}.yaml"
    y.write_text(f"path: {lst.as_posix()}\ntrain: {tr.as_posix()}\nval: {va.as_posix()}\n"
                 "nc: 3\nnames:\n  0: hold\n  1: volume\n  2: tape\n", encoding="utf-8")
    print(f"학습 목록: 우리 {len(ours)}장 x {repeat} + 공개 {len(open_tr)}장, 검증: 공개 {len(open_va)}장 → {y}", flush=True)
    return y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", required=True, choices=list(WALLS))
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--model", default="yolo11s-seg.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--gpu", default="3", help="쓸 물리 GPU 번호. CUDA_VISIBLE_DEVICES 와 같아야 한다(로컬은 0)")
    p.add_argument("--resume", action="store_true", help="같은 이름 폴더의 last.pt 에서 이어 간다")
    p.add_argument("--fraction", type=float, default=1.0, help="학습 사진 중 쓸 비율(시험용. 기본 전부)")
    p.add_argument("--lists-only", action="store_true", help="목록·yaml 만 만들고 끝냄(확인용, GPU 안 씀)")
    p.add_argument("--check-gpu-only", action="store_true", help="GPU 확인만 하고 끝냄")
    a = p.parse_args()
    root = find_root()
    name = f"detect_v2_{a.fold}_r{a.repeat}_{a.imgsz}" + ("" if a.fraction == 1.0 else f"_frac{a.fraction}")
    run_dir = HERE / "runs" / name
    if a.lists_only:
        make_lists(root, a.fold, a.repeat)
        raise SystemExit
    check_gpu(a.gpu)
    if a.check_gpu_only:
        raise SystemExit
    from ultralytics import YOLO
    if a.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"[멈춤] 이어 갈 {last} 가 없습니다.")
        print(f"이어하기: {last}", flush=True)
        YOLO(str(last)).train(resume=True, device=0, workers=a.workers, cache="ram")
        raise SystemExit
    if run_dir.exists():
        sys.exit(f"[멈춤] {run_dir} 가 이미 있습니다. 끊긴 걸 이어 가려면 --resume, 새로 하려면 그 폴더를 먼저 옮기세요.")
    y = make_lists(root, a.fold, a.repeat)
    YOLO(a.model).train(
        data=str(y),
        imgsz=a.imgsz,
        epochs=a.epochs,
        patience=30,
        batch=a.batch,
        device=0,                # CUDA_VISIBLE_DEVICES 로 고른 GPU (위에서 물리 번호까지 확인함)
        workers=a.workers,
        cache="ram",
        fraction=a.fraction,
        project=str(HERE / "runs"),
        name=name,
        exist_ok=False,
        seed=0,
    )
