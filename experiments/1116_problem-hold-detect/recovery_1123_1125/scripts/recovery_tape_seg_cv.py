from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT = Path(r"C:\S15P31A203")
ROOT = PROJECT / ".venv/tape_anchor_v2"
MANIFEST = ROOT / "hold_crop_seg_manifest.csv"
OUTPUT = ROOT / "tape_seg_cv_pos2.json"
SEED = 41
EPOCHS = 10

torch.set_num_threads(min(torch.get_num_threads(), 16))


def read_image(path, mode):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), mode)


class SegDataset(Dataset):
    def __init__(self, images, masks, indices, augment=False):
        self.images = images
        self.masks = masks
        self.indices = np.asarray(indices, np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        image = self.images[index].clone()
        mask = self.masks[index].clone()
        if self.augment:
            if random.random() < 0.5:
                image = torch.flip(image, dims=(2,))
                mask = torch.flip(mask, dims=(2,))
            turns = random.randrange(4)
            if turns:
                image = torch.rot90(image, turns, dims=(1, 2))
                mask = torch.rot90(mask, turns, dims=(1, 2))
            gain = random.uniform(0.78, 1.22)
            offset = random.uniform(-0.08, 0.08)
            image[:3] = (image[:3] * gain + offset).clamp(0.0, 1.0)
        return image, mask


class Block(nn.Module):
    def __init__(self, input_width, output_width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_width, output_width, 3, padding=1),
            nn.BatchNorm2d(output_width),
            nn.GELU(),
            nn.Conv2d(output_width, output_width, 3, padding=1),
            nn.BatchNorm2d(output_width),
            nn.GELU(),
        )

    def forward(self, values):
        return self.layers(values)


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = Block(4, 8)
        self.enc2 = Block(8, 16)
        self.center = Block(16, 24)
        self.dec2 = Block(40, 16)
        self.dec1 = Block(24, 8)
        self.output = nn.Conv2d(8, 1, 1)

    def forward(self, values):
        one = self.enc1(values)
        two = self.enc2(nn.functional.max_pool2d(one, 2))
        center = self.center(nn.functional.max_pool2d(two, 2))
        up_two = nn.functional.interpolate(center, size=two.shape[-2:], mode="bilinear", align_corners=False)
        decoded_two = self.dec2(torch.cat([up_two, two], dim=1))
        up_one = nn.functional.interpolate(decoded_two, size=one.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.dec1(torch.cat([up_one, one], dim=1)))


def load_data():
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8-sig")))
    images, masks, groups = [], [], []
    for row in rows:
        crop = read_image(PROJECT / row["crop"], cv2.IMREAD_UNCHANGED)
        mask = read_image(PROJECT / row["tape_mask"], cv2.IMREAD_GRAYSCALE)
        crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (64, 64), interpolation=cv2.INTER_NEAREST)
        rgb = crop[:, :, :3][:, :, ::-1].copy()
        target_mask = crop[:, :, 3:4]
        value = np.concatenate([rgb, target_mask], axis=2).astype(np.float32) / 255.0
        images.append(torch.from_numpy(value.transpose(2, 0, 1)))
        masks.append(torch.from_numpy((mask > 0).astype(np.float32))[None])
        groups.append(int(row["image_id"]))
    return torch.stack(images), torch.stack(masks), np.asarray(groups, np.int64), rows


def loss_function(logits, target, positive_weight):
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=torch.tensor(positive_weight),
    )
    probability = torch.sigmoid(logits)
    intersection = (probability * target).flatten(1).sum(1)
    denominator = probability.flatten(1).sum(1) + target.flatten(1).sum(1)
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    return bce + dice


def train_model(images, masks, train_indices, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = SegDataset(images, masks, train_indices, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    positives = float(masks[train_indices].sum())
    negatives = float(masks[train_indices].numel() - positives)
    positive_weight = min(max(negatives / max(positives, 1.0), 1.0), 2.0)
    model = TinyUNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=2e-4)
    for _ in range(EPOCHS):
        model.train()
        for image, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(image), target, positive_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
    return model, positive_weight


def predict(model, images, indices):
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(indices), 96):
            batch = indices[start : start + 96]
            output.append(torch.sigmoid(model(images[batch])).cpu())
    return torch.cat(output)


def safe_div(left, right):
    return left / right if right else 0.0


def metrics(target, probability, pixel_threshold=0.5, minimum_pixels=3):
    truth = target.flatten(1).sum(1).numpy() > 0
    prediction_mask = probability >= pixel_threshold
    predicted_pixels = prediction_mask.flatten(1).sum(1).numpy()
    predicted = predicted_pixels >= minimum_pixels
    tp = int(np.sum(truth & predicted))
    selected = int(predicted.sum())
    actual = int(truth.sum())
    recall = safe_div(tp, actual)
    precision = safe_div(tp, selected)
    f1 = safe_div(2 * recall * precision, recall + precision)
    positive = np.flatnonzero(truth)
    intersection = (prediction_mask & (target > 0)).flatten(1).sum(1).numpy()
    union = (prediction_mask | (target > 0)).flatten(1).sum(1).numpy()
    dice_denominator = prediction_mask.flatten(1).sum(1).numpy() + target.flatten(1).sum(1).numpy()
    return {
        "crops": len(truth),
        "positive_crops": actual,
        "selected_crops": selected,
        "true_positive_crops": tp,
        "presence_recall": recall,
        "presence_precision": precision,
        "presence_f1": f1,
        "positive_crop_mean_iou": float(np.mean(intersection[positive] / np.maximum(union[positive], 1))) if len(positive) else 0.0,
        "positive_crop_mean_dice": float(np.mean(2 * intersection[positive] / np.maximum(dice_denominator[positive], 1))) if len(positive) else 0.0,
        "pixel_threshold": pixel_threshold,
        "minimum_pixels": minimum_pixels,
    }


def main():
    images, masks, group_ids, rows = load_data()
    groups = sorted(set(group_ids.tolist()))
    fold_of = {group: index % 5 for index, group in enumerate(groups)}
    oof = torch.zeros_like(masks)
    folds = []
    started = time.time()
    for fold in range(5):
        train_indices = np.flatnonzero([fold_of[int(group)] != fold for group in group_ids])
        test_indices = np.flatnonzero([fold_of[int(group)] == fold for group in group_ids])
        model, positive_weight = train_model(images, masks, train_indices, SEED + fold * 1000)
        probability = predict(model, images, test_indices)
        oof[test_indices] = probability
        result = metrics(masks[test_indices], probability)
        folds.append(
            {
                "fold": fold,
                "test_walls": sorted(set(group_ids[test_indices].tolist())),
                "train_count": len(train_indices),
                "test_count": len(test_indices),
                "positive_weight": positive_weight,
                "metric": result,
            }
        )
        print(
            f"fold={fold + 1}/5 R={result['presence_recall']:.3f} P={result['presence_precision']:.3f} "
            f"IoU={result['positive_crop_mean_iou']:.3f}",
            flush=True,
        )

    primary = metrics(masks, oof)
    diagnostic = []
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        for minimum_pixels in (2, 3, 5, 10):
            diagnostic.append(metrics(masks, oof, threshold, minimum_pixels))
    best_f1 = max(diagnostic, key=lambda row: (row["presence_f1"], row["presence_precision"]))
    result = {
        "task": "exact tape-polygon segmentation inside hold-centred crops",
        "data": {
            "walls": len(groups),
            "crops": len(rows),
            "positive_crops": int((masks.flatten(1).sum(1) > 0).sum()),
            "negative_crops": int((masks.flatten(1).sum(1) == 0).sum()),
            "tape_annotations": 194,
        },
        "validation": "5 wall-group folds, one seed, no test-wall threshold tuning",
        "primary_fixed_operating_point": primary,
        "diagnostic_best_oof_operating_point_not_unbiased": best_f1,
        "folds": folds,
        "runtime_seconds": time.time() - started,
        "notes": [
            "Every visible tape polygon is labelled positive, including tape attached to neighbouring holds.",
            "The primary threshold (0.5, three pixels at 64x64) was fixed before evaluation.",
            "The diagnostic best threshold is selected on OOF predictions and is not a final unbiased metric.",
        ],
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUTPUT)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
