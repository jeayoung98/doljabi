from __future__ import annotations

import csv
import json
from pathlib import Path


CACHE = Path(r"C:\S15P31A203\.venv")
data = json.loads((CACHE / "recovery_extended_rank.json").read_text(encoding="utf-8"))
balanced = json.loads((CACHE / "recovery_balanced_compare.json").read_text(encoding="utf-8"))


colour_path = CACHE / "recovery_extended_colour_metrics.csv"
with colour_path.open("w", encoding="utf-8-sig", newline="") as handle:
    fields = ["scope", "colour", "method", "videos", "human", "true_positive", "selected", "recall", "precision", "f1", "mean_list"]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for scope, rows in data["colour_metrics"].items():
        for colour, methods in rows.items():
            for method, metric in methods.items():
                writer.writerow({"scope": scope, "colour": colour or "unknown", "method": method, **metric})
    for scope, rows in balanced["contact"]["colour_metrics"].items():
        for colour, metric in rows.items():
            writer.writerow({"scope": scope, "colour": colour, "method": "contact_balanced", **metric})


ablation_path = CACHE / "recovery_extended_ablation.csv"
with ablation_path.open("w", encoding="utf-8-sig", newline="") as handle:
    fields = ["feature_set", "operating_point", "recall", "precision", "f1", "selected", "mean_list"]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for name, row in data["ablations"].items():
        for point, metric in row["hybrid_fixed_oof_topk"].items():
            writer.writerow({"feature_set": name, "operating_point": point, **{key: metric[key] for key in fields[2:]}})
        for point in ("threshold_f1", "threshold_floor_plus_3pp", "topk_floor_plus_3pp"):
            metric = row["hybrid_logo"][point]
            writer.writerow({"feature_set": name, "operating_point": f"trained_{point}", **{key: metric[key] for key in fields[2:]}})


error_path = CACHE / "recovery_extended_errors.csv"
with error_path.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["method", "kind", "attribute", "count"])
    writer.writeheader()
    for method, row in data["error_attributes"].items():
        writer.writerow({"method": method, "kind": "false_positive", "attribute": "total", "count": row["false_positive_total"]})
        for attribute, count in row["false_positive_attributes_overlapping"].items():
            writer.writerow({"method": method, "kind": "false_positive", "attribute": attribute, "count": count})
        writer.writerow({"method": method, "kind": "false_negative", "attribute": "detected_total", "count": row["false_negative_detected_total"]})
        writer.writerow({"method": method, "kind": "false_negative", "attribute": "undetected_contour", "count": row["false_negative_undetected_contour"]})
        for attribute, count in row["false_negative_attributes_overlapping"].items():
            writer.writerow({"method": method, "kind": "false_negative", "attribute": attribute, "count": count})

print(colour_path)
print(ablation_path)
print(error_path)
