"""GPU 서버(H200, Jupyter 터미널)에서 검출(hold / volume) 외곽선 모델을 큰 입력으로 학습한다 (11/05).

- 로컬 train_detect.py(detect_v1_640)와 데이터·설정이 같고, 입력 크기만 바꾼다(기본 1280). 비교가 되게 한 번에 하나만 바꾼다.
  - 바뀐 것: imgsz, workers(16), cache="ram"(사진을 메모리에 올려 빠르게). 크기 증강 scale=0.5(0.5~1.5배)는 기본값 그대로.
- 이 파일은 압축 파일 맨 위에 detect_v1/ 폴더와 같이 들어간다. 압축 푼 폴더에서 실행한다.
- 서버는 여러 팀이 같이 쓴다. 받은 GPU 번호만 쓴다(CUDA_VISIBLE_DEVICES). 그러면 그 GPU 가 안에서 0번이 된다.

준비 (11/05): 서버 계정의 기본 torch 는 cu130 빌드라 드라이버(CUDA 12.8)에서 GPU 를 못 본다. 따로 venv 를 만든다.
  python3 -m venv ~/hold/venv && ~/hold/venv/bin/pip install -U pip
  ~/hold/venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ~/hold/venv/bin/pip install ultralytics
실행 (서버 터미널, 압축 푼 폴더에서, 우리 GPU 는 3번):
  CUDA_VISIBLE_DEVICES=3 nohup ~/hold/venv/bin/python train_detect_server.py --imgsz 1280 > train_1280.log 2>&1 &
  tail -f train_1280.log        # 진행 보기 (Ctrl+C 는 보기만 끈다. 학습은 계속)
결과: runs/detect_v1_<입력>/weights/best.pt (이 파일만 받아 와서 로컬 eval_detect_field.py 로 우리 벽 평가)
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--model", default="yolo11s-seg.pt")   # 로컬과 같은 COCO 사전학습 모델(없으면 자동으로 받는다)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    YOLO(a.model).train(
        data=str(HERE / "detect_v1" / "data.yaml"),
        imgsz=a.imgsz,
        epochs=a.epochs,
        patience=30,
        batch=a.batch,
        device=0,                # CUDA_VISIBLE_DEVICES 로 고른 GPU
        workers=a.workers,
        cache="ram",
        project=str(HERE / "runs"),
        name=a.name or f"detect_v1_{a.imgsz}",
        exist_ok=False,
        seed=0,
    )
