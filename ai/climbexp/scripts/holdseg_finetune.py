"""Fine-tune the ClimbInst hold seg model on our gym frames (fine-tuning kit labels, holdft_kit.py).

Every labelled polygon is one class (hold, downhold and volume alike, as in ClimbInst). VAL kit frames (dates with a
single kit frame, so no same-day wall in training) are held out as the validation set that picks the checkpoint;
the other kit frames are repeated REPEAT times (symlinks) next to the ClimbInst train split so they are ~1/6 of an
epoch. Low learning rate from the ClimbInst weights. Scored before and after on the held-out kit frames, and after
on the ClimbInst test split (forgetting check). The held-out frames were pre-labelled by an earlier ClimbInst model,
which favours it; the hand-labelled eval frames (_holdeval) are the unbiased comparison.
"""
import argparse
import json
from pathlib import Path

from holdseg_train import labelme_to_yolo

VAL = ("20250528_132306_1_e5ef0b7b", "20250921_132313_a116b8fa", "20251007_164134_5bd7b61f",
       "20260904_195756_8c822163", "20261021_203200_38a9816e", "KakaoTalk_20261101_155135288_98944029")
REPEAT = 10


def build(kit: Path, climbinst: Path, out: Path, repeat: int = REPEAT) -> Path:
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    train, val = [], []
    for jp in sorted(kit.glob("*.json")):
        lines = "\n".join(labelme_to_yolo(json.loads(jp.read_text(encoding="utf-8"))))
        names = [jp.stem] if jp.stem in VAL else [f"{jp.stem}_r{k}" for k in range(repeat)]
        for name in names:
            img = out / "images" / f"{name}.jpg"
            if not img.exists():
                img.symlink_to(jp.with_suffix(".jpg").resolve())
            (out / "labels" / f"{name}.txt").write_text(lines)
        (val if jp.stem in VAL else train).extend(str(out / "images" / f"{n}.jpg") for n in names)
    assert len(val) == len(VAL), f"missing val frames: {set(VAL) - {Path(v).stem for v in val}}"
    base = (climbinst / "train.txt").read_text().split()
    (out / "train.txt").write_text("\n".join(base + train))
    (out / "val.txt").write_text("\n".join(val))
    data = out / "finetune.yaml"
    data.write_text(f"path: {out}\ntrain: train.txt\nval: val.txt\ntest: {climbinst / 'test.txt'}\nnames:\n  0: hold\n")
    print(f"train: {len(base)} ClimbInst + {len(train)} ours ({len(train) // repeat} frames x{repeat}), val: {len(val)}")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", type=Path, required=True, help="labelled kit folder (<video>.jpg + .json)")
    ap.add_argument("--climbinst", type=Path, required=True, help="prepared ClimbInst root (train.txt, test.txt)")
    ap.add_argument("--weights", type=Path, required=True, help="ClimbInst model to start from")
    ap.add_argument("--out", type=Path, required=True, help="dataset folder to build")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="3,4")
    ap.add_argument("--project", type=Path, default=Path("runs/holdseg"))
    ap.add_argument("--name", default="finetune_ours")
    a = ap.parse_args()
    data = build(a.kit, a.climbinst, a.out)
    from ultralytics import YOLO
    one, project = a.device.split(",")[0], str(a.project.resolve())
    score = dict(data=str(data), imgsz=a.imgsz, max_det=1000, batch=4, device=one, project=project)
    model = YOLO(str(a.weights))
    model.train(data=str(data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device, project=project,
                name=a.name, optimizer="SGD", lr0=a.lr0, lrf=0.1, warmup_epochs=1, patience=15, max_det=1000,
                workers=16, plots=True)
    # after training: a val first would pin CUDA_VISIBLE_DEVICES to one GPU and break multi-GPU train
    YOLO(str(a.weights)).val(split="val", name=f"{a.name}_before", **score)
    model.val(split="val", name=f"{a.name}_after", **score)
    model.val(split="test", name=f"{a.name}_climbinst_test", **score)


if __name__ == "__main__":
    main()
