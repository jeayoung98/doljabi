from __future__ import annotations

import csv
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(r"C:\S15P31A203")
DATA = PROJECT / "experiments/1026_hold-detect/data/new_walls_11"
COCO = DATA / "new_walls_11_coco.json"
OUTPUT = PROJECT / ".venv/tape_anchor_v2"


def imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, image):
    extension = Path(path).suffix or ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError(f"failed to encode {path}")
    Path(path).write_bytes(encoded.tobytes())


def polygon(annotation):
    return np.asarray(annotation["segmentation"][0], np.float32).reshape(-1, 2)


def point_segment_distance(points, a, b):
    ab = b - a
    denominator = float(np.dot(ab, ab))
    if denominator <= 1e-12:
        return np.linalg.norm(points - a, axis=1)
    amount = np.clip(((points - a) @ ab) / denominator, 0.0, 1.0)
    closest = a + amount[:, None] * ab
    return np.linalg.norm(points - closest, axis=1)


def polygon_gap(left, right):
    left_contour = left.astype(np.float32).reshape(-1, 1, 2)
    right_contour = right.astype(np.float32).reshape(-1, 1, 2)
    if any(cv2.pointPolygonTest(right_contour, tuple(map(float, point)), False) >= 0 for point in left):
        return 0.0
    if any(cv2.pointPolygonTest(left_contour, tuple(map(float, point)), False) >= 0 for point in right):
        return 0.0
    best = float("inf")
    for source, target in ((left, right), (right, left)):
        for index in range(len(target)):
            distances = point_segment_distance(source, target[index - 1], target[index])
            best = min(best, float(distances.min()))
    return best


def polygon_colour(image, points):
    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, image.shape[1] - 1), min(y1, image.shape[0] - 1)
    patch = image[y0 : y1 + 1, x0 : x1 + 1]
    local = np.round(points - np.asarray([x0, y0])).astype(np.int32)
    mask = np.zeros(patch.shape[:2], np.uint8)
    cv2.fillPoly(mask, [local], 1)
    pixels = patch[mask > 0]
    if not len(pixels):
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(pixels, axis=0).round(2).tolist(), np.median(lab, axis=0).round(2).tolist()


def center(annotation):
    x, y, width, height = annotation["bbox"]
    return np.asarray([x + width / 2, y + height / 2], np.float32)


def make_crop(image, target, image_tapes, size=96):
    x, y, width, height = map(float, target["bbox"])
    cx, cy = x + width / 2, y + height / 2
    minimum = 0.12 * min(image.shape[:2])
    side = min(max(1.8 * max(width, height), minimum), 0.30 * min(image.shape[:2]))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pad_left, pad_top = max(-x0, 0), max(-y0, 0)
    pad_right, pad_bottom = max(x1 - image.shape[1], 0), max(y1 - image.shape[0], 0)
    clipped = image[max(y0, 0) : min(y1, image.shape[0]), max(x0, 0) : min(x1, image.shape[1])]
    crop = cv2.copyMakeBorder(
        clipped,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    mask = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1)), np.uint8)
    shifted = np.round(polygon(target) - np.asarray([x0, y0])).astype(np.int32)
    cv2.fillPoly(mask, [shifted], 255)
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    four_channel = np.dstack([crop, mask])
    return four_channel, [x0, y0, x1, y1]


def main():
    if OUTPUT.exists():
        resolved = OUTPUT.resolve()
        if resolved != (PROJECT / ".venv/tape_anchor_v2").resolve():
            raise RuntimeError(f"unexpected output path: {resolved}")
        shutil.rmtree(OUTPUT)
    (OUTPUT / "annotated").mkdir(parents=True)
    (OUTPUT / "crops").mkdir(parents=True)

    data = json.loads(COCO.read_text(encoding="utf-8"))
    categories = {row["id"]: row["name"] for row in data["categories"]}
    images = {row["id"]: row for row in data["images"]}
    by_image = defaultdict(list)
    for annotation in data["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    links = []
    crop_rows = []
    confidence_counts = Counter()
    role_counts = Counter()
    attachments = defaultdict(list)

    for image_id, image_info in images.items():
        image_path = DATA / image_info["file_name"]
        if not image_path.exists():
            suffix_match = re.search(r"(_f\d+\.jpg)$", image_info["file_name"], re.I)
            candidates = list(DATA.glob(f"*{suffix_match.group(1)}")) if suffix_match else []
            if len(candidates) == 1:
                image_path = candidates[0]
            else:
                raise FileNotFoundError(image_path)
        image = imread(image_path)
        if image is None:
            raise FileNotFoundError(image_path)
        annotations = by_image[image_id]
        targets = [row for row in annotations if categories[row["category_id"]] in ("hold", "volume")]
        tapes = [row for row in annotations if categories[row["category_id"]] == "tape"]
        annotated = image.copy()

        for tape in tapes:
            tape_polygon = polygon(tape)
            distances = sorted(
                (
                    polygon_gap(tape_polygon, polygon(target)),
                    float(np.linalg.norm(center(tape) - center(target))),
                    target,
                )
                for target in targets
            )
            gap, center_distance, target = distances[0]
            second_gap = distances[1][0] if len(distances) > 1 else float("inf")
            gap_wall = gap / max(min(image.shape[:2]), 1)
            ratio = (second_gap + 2.0) / (gap + 2.0)
            if gap_wall <= 0.010 or (gap_wall <= 0.025 and ratio >= 1.35):
                confidence = "high"
            elif gap_wall <= 0.050:
                confidence = "medium"
            else:
                confidence = "low"
            role = tape.get("attributes", {}).get("tape_role", "")
            tape_bgr, tape_lab = polygon_colour(image, tape_polygon)
            hold_bgr, hold_lab = polygon_colour(image, polygon(target))
            row = {
                "image_id": image_id,
                "image": image_info["file_name"],
                "tape_annotation_id": tape["id"],
                "role": role,
                "attached_annotation_id": target["id"],
                "attached_category": categories[target["category_id"]],
                "gap_px": round(gap, 3),
                "gap_wall": round(gap_wall, 6),
                "second_gap_px": round(second_gap, 3),
                "nearest_ratio": round(ratio, 3),
                "center_distance_px": round(center_distance, 3),
                "confidence": confidence,
                "tape_bgr": tape_bgr,
                "tape_lab_cv": tape_lab,
                "hold_bgr": hold_bgr,
                "hold_lab_cv": hold_lab,
            }
            links.append(row)
            attachments[(image_id, target["id"])].append(row)
            confidence_counts[confidence] += 1
            role_counts[role or "unknown"] += 1

            tape_points = np.round(tape_polygon).astype(np.int32)
            target_center = tuple(np.round(center(target)).astype(int))
            tape_center = tuple(np.round(center(tape)).astype(int))
            colour = (0, 255, 255) if role == "start" else (255, 0, 255) if role == "top" else (0, 165, 255)
            cv2.polylines(annotated, [tape_points], True, colour, max(2, round(min(image.shape[:2]) / 500)))
            cv2.line(annotated, tape_center, target_center, colour, max(1, round(min(image.shape[:2]) / 900)))
            cv2.putText(
                annotated,
                f"T{tape['id']} {role[:1] or '?'} -> H{target['id']} {confidence[:1]}",
                tape_center,
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.35, min(image.shape[:2]) / 2200),
                colour,
                max(1, round(min(image.shape[:2]) / 900)),
                cv2.LINE_AA,
            )

        for target in targets:
            attached = attachments.get((image_id, target["id"]), [])
            roles = {row["role"] for row in attached if row["role"]}
            if "start" in roles and "top" in roles:
                label = "mixed"
            elif "start" in roles:
                label = "start"
            elif "top" in roles:
                label = "top"
            elif attached:
                label = "unknown"
            else:
                label = "none"
            four_channel, crop_box = make_crop(image, target, tapes)
            crop_name = f"i{image_id:02d}_a{target['id']:04d}_{label}.png"
            imwrite(OUTPUT / "crops" / crop_name, four_channel)
            x, y, width, height = map(float, target["bbox"])
            crop_rows.append(
                {
                    "image_id": image_id,
                    "image": image_info["file_name"],
                    "annotation_id": target["id"],
                    "category": categories[target["category_id"]],
                    "label": label,
                    "attached_tape_ids": ";".join(str(row["tape_annotation_id"]) for row in attached),
                    "attachment_confidence": ";".join(row["confidence"] for row in attached),
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                    "center_x_norm": (x + width / 2) / image.shape[1],
                    "center_y_norm": (y + height / 2) / image.shape[0],
                    "crop_box": json.dumps(crop_box),
                    "crop": str((OUTPUT / "crops" / crop_name).relative_to(PROJECT)),
                }
            )

        scale = min(1.0, 1800 / max(annotated.shape[:2]))
        if scale < 1.0:
            annotated = cv2.resize(annotated, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        imwrite(OUTPUT / "annotated" / image_path.name, annotated)

    (OUTPUT / "tape_hold_links.json").write_text(json.dumps(links, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUTPUT / "hold_crop_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(crop_rows[0]))
        writer.writeheader()
        writer.writerows(crop_rows)
    summary = {
        "images": len(images),
        "tapes": len(links),
        "targets": len(crop_rows),
        "roles": dict(role_counts),
        "attachment_confidence": dict(confidence_counts),
        "target_labels": dict(Counter(row["label"] for row in crop_rows)),
        "notes": [
            "Tape-to-hold links are geometric proposals, not human-verified ground truth.",
            "The crop PNG stores BGR plus target-hold mask as a fourth channel.",
        ],
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
