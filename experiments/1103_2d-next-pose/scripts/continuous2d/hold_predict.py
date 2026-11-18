"""13단계 ②: 빈 벽 사진에 예전 홀드 모델(YOLO11s-seg, 공개 데이터셋 v2+ascent-spraywall로 학습, 홀드/볼륨)을 돌린다
- 모델: C:/ssafy/ai/runs/detect_v1_640/weights/best.pt (우리 암장으로는 검증 안 된 모델)
- 입력: out/wall/<영상>.jpg (원본 해상도, 관절 픽셀 좌표와 같은 기준)
- 결과: out/hold_v1/<imgsz>/<영상>.npz (cls, conf, box, 외곽선 점들) + 겹쳐 그린 확인용 그림 + hold_log.csv
- C:/ssafy/ai/.venv (ultralytics 있는 환경)로 돌린다
사용: python hold_predict.py [imgsz] [영상 stem ...]
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
WALL = ROOT / "out" / "wall"
MODEL = Path(r"C:\ssafy\ai\runs\detect_v1_640\weights\best.pt")
CONF = 0.25
COLORS = {0: (0, 200, 0), 1: (255, 120, 0)}  # 홀드 초록, 볼륨 파랑 (BGR)


def main(imgsz, only):
    out = ROOT / "out" / "hold_v1" / str(imgsz)
    (out / "draw").mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    names = model.names
    log = out / "hold_log.csv"
    for f in sorted(WALL.glob("*.jpg")):
        if only and f.stem not in only:
            continue
        if (out / (f.stem + ".npz")).exists():
            continue
        t0 = time.time()
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)  # 한글 경로라 imread 대신
        r = model.predict(img, imgsz=imgsz, conf=CONF, retina_masks=True, verbose=False)[0]
        n = 0 if r.boxes is None else len(r.boxes)
        cls = r.boxes.cls.cpu().numpy().astype(np.int8) if n else np.zeros(0, np.int8)
        conf = r.boxes.conf.cpu().numpy().astype(np.float32) if n else np.zeros(0, np.float32)
        box = r.boxes.xyxy.cpu().numpy().astype(np.float32) if n else np.zeros((0, 4), np.float32)
        polys = [p.astype(np.float32) for p in r.masks.xy] if n else []
        np.savez_compressed(out / (f.stem + ".npz"), cls=cls, conf=conf, box=box, width=img.shape[1], height=img.shape[0],
                            poly_len=np.array([len(p) for p in polys], np.int32),
                            poly=np.concatenate(polys) if polys else np.zeros((0, 2), np.float32))
        # 확인용 그림: 마스크를 반투명하게 겹치고 외곽선을 그림
        over = img.copy()
        for c, p in zip(cls, polys):
            if len(p) >= 3:
                cv2.fillPoly(over, [p.astype(np.int32)], COLORS.get(int(c), (0, 0, 255)))
        draw = cv2.addWeighted(over, 0.4, img, 0.6, 0)
        for c, p in zip(cls, polys):
            if len(p) >= 3:
                cv2.polylines(draw, [p.astype(np.int32)], True, COLORS.get(int(c), (0, 0, 255)), max(1, img.shape[1] // 600))
        cv2.imencode(".jpg", draw, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(out / "draw" / f.name))
        area = np.zeros(img.shape[:2], np.uint8)
        for p in polys:
            if len(p) >= 3:
                cv2.fillPoly(area, [p.astype(np.int32)], 1)
        row = dict(wall=f.name, width=img.shape[1], height=img.shape[0], n_hold=int((cls == 0).sum()), n_volume=int((cls == 1).sum()),
                   conf_med=round(float(np.median(conf)), 3) if n else np.nan, mask_area=round(float(area.mean()), 4),
                   sec=round(time.time() - t0, 1))
        new = not log.exists()
        with open(log, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as fp:
            wr = csv.DictWriter(fp, fieldnames=list(row))
            if new:
                wr.writeheader()
            wr.writerow(row)
        print(f.stem, row["n_hold"], row["n_volume"], row["sec"], flush=True)
    print("done", names, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    main(int(a[0]) if a else 640, set(a[1:]))
