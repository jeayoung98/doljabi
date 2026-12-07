from __future__ import annotations

import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


PROJECT = Path(r"C:\S15P31A203")
ROOT = PROJECT / ".venv/tape_anchor"
MANIFEST = ROOT / "hold_crop_manifest.csv"
COCO = PROJECT / "experiments/1026_hold-detect/data/new_walls_11/new_walls_11_coco.json"
OUTPUT = ROOT / "tape_crop_cv.json"
SEEDS = (11, 41, 89)
EPOCHS = 45
LABELS = ("none", "start", "top")
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}

torch.set_num_threads(min(torch.get_num_threads(), 16))


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def safe_div(left, right):
    return left / right if right else 0.0


class CropDataset(Dataset):
    def __init__(self, images, geometry, labels, indices, augment=False):
        self.images = images
        self.geometry = geometry
        self.labels = labels
        self.indices = np.asarray(indices, np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        value = self.images[index].clone()
        if self.augment:
            if random.random() < 0.5:
                value = torch.flip(value, dims=(2,))
            rgb = value[:3]
            gain = random.uniform(0.78, 1.22)
            offset = random.uniform(-0.08, 0.08)
            rgb = (rgb * gain + offset).clamp(0.0, 1.0)
            if random.random() < 0.35:
                rgb = (rgb + torch.randn_like(rgb) * 0.025).clamp(0.0, 1.0)
            value[:3] = rgb
        return value, self.geometry[index], self.labels[index]


class TinyTapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.geometry = nn.Sequential(nn.Linear(6, 16), nn.GELU(), nn.LayerNorm(16))
        self.output = nn.Sequential(nn.Linear(80, 48), nn.GELU(), nn.Dropout(0.15), nn.Linear(48, 3))

    def forward(self, image, geometry):
        visual = self.image(image).flatten(1)
        spatial = self.geometry(geometry)
        return self.output(torch.cat([visual, spatial], dim=1))


def load_data():
    coco = json.loads(COCO.read_text(encoding="utf-8"))
    dimensions = {row["id"]: (row["width"], row["height"]) for row in coco["images"]}
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8-sig")))
    kept = []
    excluded = Counter()
    for row in rows:
        label = row["label"]
        confidences = [value for value in row["attachment_confidence"].split(";") if value]
        if label not in LABEL_TO_INDEX:
            excluded[label] += 1
            continue
        if label != "none" and "low" in confidences:
            excluded["low_confidence_positive"] += 1
            continue
        kept.append(row)

    images, geometry, labels, image_ids, metadata = [], [], [], [], []
    for row in kept:
        path = PROJECT / row["crop"]
        crop = read_image(path)
        if crop is None or crop.ndim != 3 or crop.shape[2] != 4:
            raise RuntimeError(f"invalid crop: {path}")
        rgb = crop[:, :, :3][:, :, ::-1].copy()
        mask = crop[:, :, 3:4]
        value = np.concatenate([rgb, mask], axis=2).astype(np.float32) / 255.0
        value = torch.from_numpy(value.transpose(2, 0, 1))
        image_id = int(row["image_id"])
        image_width, image_height = dimensions[image_id]
        width, height = float(row["width"]), float(row["height"])
        spatial = torch.tensor(
            [
                float(row["center_x_norm"]),
                float(row["center_y_norm"]),
                math.log1p(width / image_width * 20.0) / 3.0,
                math.log1p(height / image_height * 20.0) / 3.0,
                math.log(max(width / max(height, 1.0), 1e-3)) / 3.0,
                float(row["category"] == "volume"),
            ],
            dtype=torch.float32,
        )
        images.append(value)
        geometry.append(spatial)
        labels.append(LABEL_TO_INDEX[row["label"]])
        image_ids.append(image_id)
        metadata.append(row)
    return (
        torch.stack(images),
        torch.stack(geometry),
        torch.tensor(labels, dtype=torch.long),
        np.asarray(image_ids, np.int64),
        metadata,
        dict(excluded),
    )


def train_model(images, geometry, labels, train_indices, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    counts = np.bincount(labels[train_indices].numpy(), minlength=3)
    sample_weights = np.asarray([1.0 / max(counts[int(labels[index])], 1) for index in train_indices], np.float64)
    sampler = WeightedRandomSampler(
        torch.from_numpy(sample_weights),
        num_samples=len(train_indices),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    dataset = CropDataset(images, geometry, labels, train_indices, augment=True)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler, num_workers=0)
    model = TinyTapeNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=2e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    for _ in range(EPOCHS):
        model.train()
        for batch_images, batch_geometry, batch_labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_images, batch_geometry), batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
    return model


def predict(model, images, geometry, indices):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            batch = indices[start : start + 128]
            outputs.append(torch.softmax(model(images[batch], geometry[batch]), dim=1))
    return torch.cat(outputs).numpy()


def metrics(target, probability, threshold=0.5):
    target = np.asarray(target, np.int64)
    prediction = probability.argmax(axis=1)
    confusion = np.zeros((3, 3), np.int64)
    for truth, guess in zip(target, prediction):
        confusion[truth, guess] += 1

    per_class = {}
    for index, label in enumerate(LABELS):
        true_positive = int(confusion[index, index])
        actual = int(confusion[index].sum())
        selected = int(confusion[:, index].sum())
        recall = safe_div(true_positive, actual)
        precision = safe_div(true_positive, selected)
        f1 = safe_div(2 * recall * precision, recall + precision)
        per_class[label] = {
            "support": actual,
            "selected": selected,
            "true_positive": true_positive,
            "recall": recall,
            "precision": precision,
            "f1": f1,
        }

    presence_target = target != 0
    presence_score = 1.0 - probability[:, 0]
    presence_prediction = presence_score >= threshold
    tp = int(np.sum(presence_target & presence_prediction))
    actual = int(presence_target.sum())
    selected = int(presence_prediction.sum())
    recall = safe_div(tp, actual)
    precision = safe_div(tp, selected)
    f1 = safe_div(2 * recall * precision, recall + precision)
    return {
        "count": len(target),
        "accuracy": float(np.mean(prediction == target)),
        "macro_f1": float(np.mean([row["f1"] for row in per_class.values()])),
        "confusion_truth_rows_prediction_columns": confusion.tolist(),
        "per_class": per_class,
        "tape_presence_at_0.5": {
            "support": actual,
            "selected": selected,
            "true_positive": tp,
            "recall": recall,
            "precision": precision,
            "f1": f1,
        },
    }


def main():
    images, geometry, labels, image_ids, metadata, excluded = load_data()
    groups = sorted(set(image_ids.tolist()))
    fold_of = {group: index % 5 for index, group in enumerate(groups)}
    started = time.time()
    runs = []
    for seed in SEEDS:
        oof_probability = np.zeros((len(labels), 3), np.float32)
        fold_rows = []
        for fold in range(5):
            train_indices = np.flatnonzero([fold_of[int(group)] != fold for group in image_ids])
            test_indices = np.flatnonzero([fold_of[int(group)] == fold for group in image_ids])
            model = train_model(images, geometry, labels, train_indices, seed + fold * 1000)
            probability = predict(model, images, geometry, test_indices)
            oof_probability[test_indices] = probability
            fold_metric = metrics(labels[test_indices].numpy(), probability)
            fold_rows.append(
                {
                    "fold": fold,
                    "test_walls": sorted(set(image_ids[test_indices].tolist())),
                    "train_count": len(train_indices),
                    "test_count": len(test_indices),
                    "metric": fold_metric,
                }
            )
            presence = fold_metric["tape_presence_at_0.5"]
            print(
                f"seed={seed} fold={fold + 1}/5 presence R={presence['recall']:.3f} P={presence['precision']:.3f}",
                flush=True,
            )
        run_metric = metrics(labels.numpy(), oof_probability)
        runs.append(
            {
                "seed": seed,
                "metric": run_metric,
                "folds": fold_rows,
                "oof": [
                    {
                        "image_id": int(image_ids[index]),
                        "annotation_id": int(metadata[index]["annotation_id"]),
                        "truth": LABELS[int(labels[index])],
                        "probability": {
                            label: float(oof_probability[index, label_index])
                            for label_index, label in enumerate(LABELS)
                        },
                    }
                    for index in range(len(labels))
                ],
            }
        )

    aggregate = {}
    for key in ("accuracy", "macro_f1"):
        values = np.asarray([run["metric"][key] for run in runs])
        aggregate[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    for key in ("recall", "precision", "f1"):
        values = np.asarray([run["metric"]["tape_presence_at_0.5"][key] for run in runs])
        aggregate[f"presence_{key}"] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    for label in LABELS:
        for key in ("recall", "precision", "f1"):
            values = np.asarray([run["metric"]["per_class"][label][key] for run in runs])
            aggregate[f"{label}_{key}"] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}

    result = {
        "task": "hold-centred crop classification for none/start/top tape",
        "data": {
            "walls": len(groups),
            "samples": len(labels),
            "class_counts": {LABELS[index]: int((labels == index).sum()) for index in range(3)},
            "excluded": excluded,
        },
        "validation": "5 wall-group folds, 3 training seeds, fixed threshold 0.5",
        "model": "small 4-channel CNN (RGB plus target-hold mask) with geometry features, trained from scratch",
        "aggregate": aggregate,
        "runs": runs,
        "runtime_seconds": time.time() - started,
        "limitations": [
            "Tape-to-hold labels are geometric proposals and have not been fully human-verified.",
            "Only 11 independent wall images are available.",
            "This evaluates crop classification on labelled wall photos, not yet the 53 route videos.",
        ],
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUTPUT)
    print(json.dumps({"data": result["data"], "aggregate": aggregate, "runtime_seconds": result["runtime_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
