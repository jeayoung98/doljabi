from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


PROJECT = Path(r"C:\S15P31A203")
ROOT = PROJECT / ".venv/tape_anchor"
COCO = PROJECT / "experiments/1026_hold-detect/data/new_walls_11/new_walls_11_coco.json"
LINKS = ROOT / "tape_hold_links.json"
OUTPUT = ROOT / "crop_size_grid.json"


def intersection_fraction(box, crop):
    x, y, width, height = box
    x0, y0, x1, y1 = crop
    overlap_width = max(min(x + width, x1) - max(x, x0), 0.0)
    overlap_height = max(min(y + height, y1) - max(y, y0), 0.0)
    return overlap_width * overlap_height / max(width * height, 1.0)


def main():
    data = json.loads(COCO.read_text(encoding="utf-8"))
    categories = {row["id"]: row["name"] for row in data["categories"]}
    images = {row["id"]: row for row in data["images"]}
    annotations = {row["id"]: row for row in data["annotations"]}
    by_image_tapes = defaultdict(list)
    targets = []
    for row in data["annotations"]:
        category = categories[row["category_id"]]
        if category == "tape":
            by_image_tapes[row["image_id"]].append(row)
        elif category in ("hold", "volume"):
            targets.append(row)
    links = json.loads(LINKS.read_text(encoding="utf-8"))
    attached = defaultdict(list)
    for row in links:
        attached[(row["image_id"], row["attached_annotation_id"])].append(annotations[row["tape_annotation_id"]])

    results = []
    for factor in (1.2, 1.5, 1.8, 2.0, 2.4, 3.0):
        for minimum_fraction in (0.04, 0.05, 0.06, 0.08, 0.10, 0.12):
            for cap_fraction in (0.20, 0.25, 0.30, 0.40):
                crop_positive = 0
                link_seen_25 = link_seen_50 = link_seen_80 = 0
                total_links = 0
                attached_target_seen = attached_targets = 0
                for target in targets:
                    image = images[target["image_id"]]
                    short = min(image["width"], image["height"])
                    x, y, width, height = target["bbox"]
                    cx, cy = x + width / 2, y + height / 2
                    side = min(max(factor * max(width, height), minimum_fraction * short), cap_fraction * short)
                    crop = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
                    any_tape = any(intersection_fraction(tape["bbox"], crop) > 0 for tape in by_image_tapes[target["image_id"]])
                    crop_positive += int(any_tape)
                    target_links = attached.get((target["image_id"], target["id"]), [])
                    if target_links:
                        attached_targets += 1
                        coverages = [intersection_fraction(tape["bbox"], crop) for tape in target_links]
                        attached_target_seen += int(max(coverages) >= 0.5)
                        for coverage in coverages:
                            total_links += 1
                            link_seen_25 += int(coverage >= 0.25)
                            link_seen_50 += int(coverage >= 0.50)
                            link_seen_80 += int(coverage >= 0.80)
                results.append(
                    {
                        "factor": factor,
                        "minimum_fraction": minimum_fraction,
                        "cap_fraction": cap_fraction,
                        "positive_crops": crop_positive,
                        "positive_crop_fraction": crop_positive / len(targets),
                        "links": total_links,
                        "link_coverage_at_least_25": link_seen_25 / total_links,
                        "link_coverage_at_least_50": link_seen_50 / total_links,
                        "link_coverage_at_least_80": link_seen_80 / total_links,
                        "attached_targets": attached_targets,
                        "attached_target_recall_at_50": attached_target_seen / attached_targets,
                    }
                )
    feasible = [row for row in results if row["attached_target_recall_at_50"] >= 0.95]
    best = min(feasible, key=lambda row: (row["positive_crops"], -row["link_coverage_at_least_50"]))
    output = {
        "objective": "minimise crop contamination while retaining at least 95% of auto-attached targets",
        "best": best,
        "top10": sorted(feasible, key=lambda row: (row["positive_crops"], -row["link_coverage_at_least_50"]))[:10],
        "all": results,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best": best, "top10": output["top10"]}, ensure_ascii=False, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
