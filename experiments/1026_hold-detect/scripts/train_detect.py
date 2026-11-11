"""검출(hold / volume) 외곽선 모델 학습 — detect_v1, 입력 640.

증강은 Ultralytics 기본값을 그대로 쓴다 (색 증강 hsv_h 포함 — 외곽선 모델은 모든 색의 홀드를 찾아야 하므로).
겹친 외곽선(볼륨 위 홀드)은 overlap_mask 기본값(True)으로 작은 쪽이 위에 오도록 처리된다.

실행: C:\\ssafy\\ai 에서 .venv\\Scripts\\python.exe scripts\\train_detect.py
"""
import os

from ultralytics import YOLO

ROOT = "C:/ssafy/ai"

if __name__ == "__main__":       # 윈도우에서 데이터 로더 워커를 쓰려면 필요
    os.chdir(ROOT)               # 자동 다운로드 파일이 다른 폴더(레포 등)에 생기지 않게
    if os.name == "nt":          # 이 프로그램이 도는 동안만 PC 절전 진입을 막는다 (끝나면 자동 해제, 설정 변경 없음)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    model = YOLO(f"{ROOT}/yolo11s-seg.pt")
    model.train(
        data=f"{ROOT}/datasets/detect_v1/data.yaml",
        imgsz=640,
        epochs=100,
        patience=30,             # valid 점수가 30 epoch 동안 안 오르면 멈춤
        batch=16,
        device=0,
        project=f"{ROOT}/runs",
        name="detect_v1_640",
        exist_ok=False,          # 같은 이름 결과가 있으면 덮어쓰지 않고 detect_v1_6402 처럼 새로 만든다
        seed=0,
    )
