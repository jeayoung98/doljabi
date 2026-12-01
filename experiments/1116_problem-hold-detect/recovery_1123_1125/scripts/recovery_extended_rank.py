from __future__ import annotations

from collections import Counter, defaultdict
import contextlib
import csv
import io
import json
from pathlib import Path
import runpy

import cv2
import numpy as np


PROJECT = Path(r"C:\S15P31A203")
CACHE = PROJECT / ".venv"


with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(CACHE / "recovery_rank_experiment.py"))

extended = json.loads((CACHE / "recovery_extended_features.json").read_text(encoding="utf-8"))
feature_names = list(extended["feature_names"])
rows_by_video = ns["rows_by_video"]
videos = ns["videos"]
records = ns["records"]
fixed = ns["fixed"]
original_names = list(ns["FEATURE_NAMES"])
original = {
    (video, row["key"]): list(row["features"])
    for video in videos
    for row in rows_by_video[video]
}

groups = {
    "original": [],
    "distribution": list(range(0, 14)),
    "contact": list(range(14, 18)),
    "graph": list(range(18, 22)),
    "tape": list(range(22, 26)),
    "distribution_contact": list(range(0, 18)),
    "contact_graph": list(range(14, 22)),
    "graph_tape": list(range(18, 26)),
    "all_extended": list(range(26)),
}


def set_features(indices):
    for video in videos:
        video_ext = extended["per_video"].get(video, {})
        for row in rows_by_video[video]:
            values = video_ext.get(row["key"], [0.0] * len(feature_names))
            row["features"] = original[(video, row["key"])] + [float(values[i]) for i in indices]


def fixed_hybrids(oof):
    out = {}
    selections = {}
    for k in (1, 2, 3):
        selection, metric = ns["fixed_oof_hybrid_topk"](oof, k)
        out[f"add_top_{k}"] = metric
        selections[f"add_top_{k}"] = selection
    return out, selections


ablations = {}
oof_by_name = {}
selections_by_name = {}
for name, indices in groups.items():
    set_features(indices)
    cv2fold, _ = ns["cross_validate"]("2fold")
    cvlogo, ooflogo = ns["cross_validate"]("logo")
    hybrid2 = ns["cross_validate_hybrid"]("2fold")
    hybridlogo = ns["cross_validate_hybrid"]("logo")
    fixed_oof, selections = fixed_hybrids(ooflogo)
    ablations[name] = {
        "added_features": [feature_names[i] for i in indices],
        "ranker_2fold": cv2fold,
        "ranker_logo": cvlogo,
        "hybrid_2fold": hybrid2,
        "hybrid_logo": hybridlogo,
        "hybrid_fixed_oof_topk": fixed_oof,
    }
    oof_by_name[name] = ooflogo
    selections_by_name[name] = selections
    point = fixed_oof["add_top_2"]
    print(
        f"{name}: top2 recall={point['recall']:.4f} precision={point['precision']:.4f} "
        f"logo-ranker={cvlogo['topk_recall_floor']['recall']:.4f}/{cvlogo['topk_recall_floor']['precision']:.4f}",
        flush=True,
    )


# The complete feature set is the pre-declared final model. Ablation winners below are diagnostic only.
final_name = "all_extended"
final_oof = oof_by_name[final_name]
final_selections = selections_by_name[final_name]
final_selection = final_selections["add_top_2"]
baseline_selection = fixed["baseline"]
bootstrap = {
    f"add_top_{k}_vs_baseline": ns["group_bootstrap_difference"](
        baseline_selection, final_selections[f"add_top_{k}"]
    )
    for k in (1, 2, 3)
}


def trained_logo_hybrid_selection(mode, recall_margin=0.0):
    """Choose the operating point using only the other 18 shooting groups."""
    shooting_groups = sorted(
        {records[video].g for video in videos},
        key=lambda value: "null" if value is None else value,
    )
    selection = {video: set() for video in videos}
    choices = []
    for shooting_group in shooting_groups:
        train = [video for video in videos if records[video].g != shooting_group]
        test = [video for video in videos if records[video].g == shooting_group]
        model = ns["fit_logistic"](train)
        train_scores, _, train_rows = ns["predict"](model, train)
        test_scores, _, test_rows = ns["predict"](model, test)
        target = min(
            0.99,
            ns["selection_metrics"](fixed["baseline"], train)["recall"] + recall_margin,
        )
        choice = ns["hybrid_train_choice"](
            train,
            train_scores,
            train_rows,
            mode,
            target if "floor" in mode else 0.0,
        )
        keep = ns["hybrid_test_keep"](test, test_scores, test_rows, mode, choice)
        for row, selected in zip(test_rows, keep):
            if selected:
                selection[row["video"]].add(row["index"])
        choices.append(choice)
    return selection, choices


trained_specs = {
    "threshold_f1": ("threshold_f1", 0.0),
    "topk_f1": ("topk_f1", 0.0),
    "threshold_floor_plus_3pp": ("threshold_floor", 0.03),
    "topk_floor_plus_3pp": ("topk_floor", 0.03),
}
trained_hybrid = {}
trained_hybrid_selections = {}
for name, (mode, margin) in trained_specs.items():
    selection, choices = trained_logo_hybrid_selection(mode, margin)
    trained_hybrid_selections[name] = selection
    trained_hybrid[name] = {
        "metrics": ns["selection_metrics"](selection),
        "choices": choices,
        "vs_baseline": ns["group_bootstrap_difference"](baseline_selection, selection),
        "vs_majority_add": ns["group_bootstrap_difference"](fixed["majority_add"], selection),
    }


def subset_metric(selection, subset):
    return ns["selection_metrics"](selection, subset)


individual_colours = sorted({records[video].c for video in videos})
colour_groups = {
    "vivid": ["빨강", "핑크", "보라", "주황", "노랑"],
    "blue_green": ["파랑", "초록", "연두"],
    "achromatic": ["검정", "흰색", "회색"],
}
colour_metrics = {"individual": {}, "groups": {}}
for colour in individual_colours:
    subset = [video for video in videos if records[video].c == colour]
    colour_metrics["individual"][colour] = {
        "baseline": subset_metric(baseline_selection, subset),
        "final_top2": subset_metric(final_selection, subset),
    }
for group_name, colours in colour_groups.items():
    subset = [video for video in videos if records[video].c in colours]
    colour_metrics["groups"][group_name] = {
        "baseline": subset_metric(baseline_selection, subset),
        "final_top2": subset_metric(final_selection, subset),
    }


def error_attributes(selection):
    fp = Counter()
    fn = Counter()
    detected_fn = 0
    for video in videos:
        rec = records[video]
        chosen = selection[video]
        inverse = {value: key for key, value in rec.idx.items()}
        volume_members = set().union(*rec.vol.values()) if rec.vol else set()
        start_centres = [rec.cen[str(key)] for key in rec.start if str(key) in rec.cen]
        start_x = sum(value[0] for value in start_centres) / len(start_centres) if start_centres else None
        for index in chosen - rec.clicked:
            key_string = inverse.get(index)
            key = next((candidate for candidate in rec.hv if str(candidate) == key_string), None)
            colour = rec.lc.get(key)
            if key in rec.start:
                fp["wrong_start"] += 1
            if key in rec.vol or key in volume_members:
                fp["volume"] += 1
            if colour is None:
                fp["colour_missing"] += 1
            elif colour[1] < 12:
                fp["achromatic"] += 1
            else:
                fp["chromatic"] += 1
            if start_x is not None and key_string in rec.cen and abs(rec.cen[key_string][0] - start_x) > 0.3:
                fp["farther_than_x0.3"] += 1
        for index in rec.clicked - chosen:
            detected_fn += 1
            key_string = inverse.get(index)
            key = next((candidate for candidate in rec.hv if str(candidate) == key_string), None)
            colour = rec.lc.get(key)
            if colour is None:
                fn["colour_missing"] += 1
            elif colour[1] < 12:
                fn["achromatic"] += 1
            else:
                fn["chromatic"] += 1
            values = extended["per_video"].get(video, {}).get(str(key), [0.0] * 26)
            if values[16] > 0:
                fn["contacted_by_both_hands_or_more"] += 1
            if values[20] <= 0:
                fn["graph_unreachable"] += 1
            if values[22] <= 0:
                fn["no_near_tape_candidate"] += 1
    return {
        "false_positive_total": sum(len(selection[video] - records[video].clicked) for video in videos),
        "false_positive_attributes_overlapping": dict(fp.most_common()),
        "false_negative_detected_total": detected_fn,
        "false_negative_undetected_contour": sum(records[video].und for video in videos),
        "false_negative_attributes_overlapping": dict(fn.most_common()),
    }


errors = {
    "baseline": error_attributes(baseline_selection),
    "final_top2": error_attributes(final_selection),
}


# Diagnostic LOGO PR curve for the complete feature set.
oof_scores = np.asarray([row["score"] for row in final_oof], float)
thresholds = sorted(set(float(value) for value in np.quantile(oof_scores, np.linspace(0, 1, 151))), reverse=True)
pr_rows = []
for threshold in thresholds:
    keep = oof_scores >= threshold
    human, found, selected, recall, precision, f1 = ns["metric_from_binary"](videos, final_oof, keep)
    pr_rows.append({
        "threshold": threshold,
        "human": human,
        "true_positive": found,
        "selected": selected,
        "recall": recall,
        "precision": precision,
        "f1": f1,
    })

csv_path = CACHE / "recovery_extended_pr.csv"
with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(pr_rows[0]))
    writer.writeheader()
    writer.writerows(pr_rows)


def draw_pr(rows, output):
    width, height = 1100, 760
    left, right, top, bottom = 100, 50, 70, 90
    image = np.full((height, width, 3), 255, np.uint8)
    pw, ph = width - left - right, height - top - bottom

    def point(recall, precision):
        return int(left + recall * pw), int(top + (1 - precision) * ph)

    for tick in np.linspace(0, 1, 11):
        x, _ = point(float(tick), 0)
        _, y = point(0, float(tick))
        cv2.line(image, (x, top), (x, height - bottom), (230, 230, 230), 1)
        cv2.line(image, (left, y), (width - right, y), (230, 230, 230), 1)
        cv2.putText(image, f"{tick:.1f}", (x - 16, height - bottom + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(image, f"{tick:.1f}", (left - 50, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.rectangle(image, (left, top), (width - right, height - bottom), (20, 20, 20), 2)
    points = [point(row["recall"], row["precision"]) for row in sorted(rows, key=lambda row: row["recall"])]
    cv2.polylines(image, [np.asarray(points, np.int32)], False, (180, 80, 20), 3, cv2.LINE_AA)
    markers = {
        "baseline": ns["selection_metrics"](baseline_selection),
        "all+top1": ablations[final_name]["hybrid_fixed_oof_topk"]["add_top_1"],
        "all+top2": ablations[final_name]["hybrid_fixed_oof_topk"]["add_top_2"],
        "all+top3": ablations[final_name]["hybrid_fixed_oof_topk"]["add_top_3"],
    }
    colours = {"baseline": (50, 50, 210), "all+top1": (30, 150, 40), "all+top2": (180, 40, 160), "all+top3": (180, 80, 20)}
    for number, (name, metric) in enumerate(markers.items()):
        p = point(metric["recall"], metric["precision"])
        cv2.circle(image, p, 8, colours[name], -1, cv2.LINE_AA)
        cv2.putText(image, name, (p[0] + 10, p[1] - 10 + 18 * number), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colours[name], 2, cv2.LINE_AA)
    cv2.putText(image, "Precision", (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, "Extended feature LOGO hold-ranker PR curve", (245, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, "Recall", (width // 2 - 35, height - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.imwrite(str(output), image)


png_path = CACHE / "recovery_extended_pr.png"
draw_pr(pr_rows, png_path)


# Tape coverage explains whether the weak detector contributed information.
tape_values = [
    values
    for video in videos
    for values in extended["per_video"].get(video, {}).values()
]
tape_coverage = {
    "candidate_holds": len(tape_values),
    "holds_with_near_tape_candidate": sum(values[22] > 0 for values in tape_values),
    "videos_with_near_tape_candidate": sum(
        any(values[22] > 0 for values in extended["per_video"].get(video, {}).values())
        for video in videos
    ),
    "near_score_quantiles": np.quantile([values[22] for values in tape_values], [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1]).tolist(),
}


result = {
    "dataset": ns["result"]["dataset"],
    "feature_names_original": original_names,
    "feature_names_extended": feature_names,
    "ablations": ablations,
    "final_predeclared": final_name,
    "final_bootstrap_vs_baseline": bootstrap,
    "trained_logo_hybrid_operating_points": trained_hybrid,
    "colour_metrics": colour_metrics,
    "error_attributes": errors,
    "tape_coverage": tape_coverage,
    "outputs": {"pr_csv": str(csv_path), "pr_png": str(png_path)},
    "notes": [
        "all_extended was selected before reading ablation outcomes; ablation winners are exploratory.",
        "OOF fixed top-k adds ranked non-majority candidates to the first-4-hand-move majority selection.",
        "Tape detector was trained CPU-only on all 11 recovered labelled wall images and is not a held-out tape benchmark.",
    ],
}
output_path = CACHE / "recovery_extended_rank.json"
output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(output_path)
print(json.dumps({
    "baseline": ns["selection_metrics"](baseline_selection),
    "final": ablations[final_name]["hybrid_fixed_oof_topk"],
    "bootstrap": bootstrap,
    "tape_coverage": tape_coverage,
}, ensure_ascii=False, indent=2))
