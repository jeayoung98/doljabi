from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(r"C:\S15P31A203")
ROOT = PROJECT / ".venv/tape_anchor_v2"
SOURCE = ROOT / "hold_crop_manifest.csv"
OUTPUT = ROOT / "hold_crop_seg_manifest.csv"
MASK_DIR = ROOT / "masks"
COCO = PROJECT / "experiments/1026_hold-detect/data/new_walls_11/new_walls_11_coco.json"


def imwrite(path, image):
    ok, encoded = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise RuntimeError(path)
    Path(path).write_bytes(encoded.tobytes())


def main():
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(COCO.read_text(encoding="utf-8"))
    categories = {row["id"]: row["name"] for row in data["categories"]}
    tapes = defaultdict(list)
    for annotation in data["annotations"]:
        if categories[annotation["category_id"]] == "tape":
            tapes[annotation["image_id"]].append(annotation)

    rows = list(csv.DictReader(SOURCE.open(encoding="utf-8-sig")))
    output_rows = []
    counts = Counter()
    role_counts = Counter()
    for row in rows:
        x0, y0, x1, y1 = json.loads(row["crop_box"])
        width, height = max(x1 - x0, 1), max(y1 - y0, 1)
        mask = np.zeros((height, width), np.uint8)
        roles = set()
        visible_ids = []
        for tape in tapes[int(row["image_id"])]:
            points = np.asarray(tape["segmentation"][0], np.float32).reshape(-1, 2)
            shifted = np.round(points - np.asarray([x0, y0])).astype(np.int32)
            before = int(mask.sum())
            cv2.fillPoly(mask, [shifted], 255)
            if int(mask.sum()) > before:
                visible_ids.append(tape["id"])
                role = tape.get("attributes", {}).get("tape_role", "") or "unknown"
                roles.add(role)
        mask = cv2.resize(mask, (96, 96), interpolation=cv2.INTER_NEAREST)
        mask_name = Path(row["crop"]).stem + "_tape.png"
        mask_path = MASK_DIR / mask_name
        imwrite(mask_path, mask)
        positive_pixels = int(np.sum(mask > 0))
        has_tape = positive_pixels > 0
        counts["with_tape" if has_tape else "without_tape"] += 1
        for role in roles:
            role_counts[role] += 1
        output_rows.append(
            {
                **row,
                "tape_mask": str(mask_path.relative_to(PROJECT)),
                "has_any_tape_in_crop": int(has_tape),
                "tape_pixels_96": positive_pixels,
                "visible_tape_ids": ";".join(map(str, visible_ids)),
                "visible_roles": ";".join(sorted(roles)),
            }
        )

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    summary = {
        "samples": len(output_rows),
        "presence": dict(counts),
        "roles_in_positive_crops_nonexclusive": dict(role_counts),
        "label_definition": "Every tape polygon visible in a crop is positive, regardless of which hold it is attached to.",
    }
    (ROOT / "seg_prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
