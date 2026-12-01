from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


PROJECT = Path(r"C:\S15P31A203")
BACKUP = Path(r"G:\내 드라이브\GPU서버_백업_1119")
SOURCE = BACKUP / "hold/detect_v3/all"
BASE_MODEL = BACKUP / "hold/best_tower_640.pt"
WORK = PROJECT / ".venv/tape_cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default="all11")
    args = parser.parse_args()

    images = sorted(SOURCE.glob("images/*"))
    if len(images) != 11:
        raise RuntimeError(f"expected 11 images, got {len(images)}")
    run_dir = WORK / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    train_file = run_dir / "train.txt"
    train_file.write_text("\n".join(str(path) for path in images) + "\n", encoding="utf-8")
    data_file = run_dir / "data.yaml"
    data_file.write_text(
        "\n".join(
            [
                f"path: {SOURCE.as_posix()}",
                f"train: {train_file.as_posix()}",
                f"val: {train_file.as_posix()}",
                "names:",
                "  0: hold",
                "  1: volume",
                "  2: tape",
                "",
            ]
        ),
        encoding="utf-8",
    )
    model = YOLO(str(BASE_MODEL))
    result = model.train(
        data=str(data_file),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=2,
        workers=0,
        device="cpu",
        project=str(WORK / "runs"),
        name=args.name,
        exist_ok=True,
        cache="ram",
        amp=False,
        patience=0,
        plots=False,
        save=True,
        verbose=True,
    )
    summary = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "images": [path.name for path in images],
        "save_dir": str(result.save_dir),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
