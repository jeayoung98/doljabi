from __future__ import annotations

from collections import Counter
import csv
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unicodedata

import cv2
import numpy as np
import pandas as pd


sys.dont_write_bytecode = True
PROJECT = Path(r"C:\S15P31A203")
CACHE = PROJECT / ".venv"
BACKUP = Path(r"G:\내 드라이브\GPU서버_백업_1119")
OUT_DIR = BACKUP / "dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol"
LABELS_PATH = BACKUP / "dolj/lab_labels.csv"
EXP_DIR = PROJECT / "experiments/1116_problem-hold-detect"


def module_from(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


iph = module_from(EXP_DIR / "improve_problem_holds.py", "improve_problem_holds_followup")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


baseline = load_json(CACHE / "recovery_baseline.json")
holds = load_json(OUT_DIR / "_nextmove/holds.json")
labels = pd.read_csv(LABELS_PATH)
labels["file_name"] = labels.file_name.astype(str).map(
    lambda value: unicodedata.normalize("NFC", value)
)


def segments_of(video: str) -> np.ndarray:
    meta = load_json(OUT_DIR / video / "meta.json")
    source = unicodedata.normalize("NFC", Path(meta["source_path"]).name)
    return labels[
        (labels.file_name == source) & labels.seg_type.isin(["move", "top"])
    ][["start_frame", "end_frame"]].to_numpy()


def hand_move_sequence(video: str) -> list[str]:
    segments = segments_of(video)
    try:
        moves = pd.read_csv(OUT_DIR / video / "experiments/contacts/moves.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return []
    moves = moves[~moves.same_hold.astype(bool)]
    frame = moves.contact_frame.to_numpy()[:, None]
    moves = moves[
        ((frame >= segments[:, 0]) & (frame <= segments[:, 1])).any(axis=1)
    ].sort_values("contact_ms")
    return [
        str(target)
        for limb, target in zip(moves.limb, moves.to_hold)
        if limb in ("LH", "RH")
    ]


records = {}
sequences = {}
for number, (video, data) in enumerate(baseline["per_video"].items(), 1):
    bundle_holds = load_json(OUT_DIR / video / "holds.json")
    index = {
        str(hold["hold_id"]): idx for idx, hold in enumerate(bundle_holds)
    }
    records[video] = NS(
        a=video,
        v=data["human_id"],
        g=data["group"],
        c=data["colour"],
        hv=holds[video],
        start=tuple(data["start"]),
        lc={key: tuple(value) for key, value in data["lch"].items()},
        vol={key: set(value) for key, value in data["volumes"].items()},
        idx=index,
        cen={key: tuple(value) for key, value in data["centers"].items()},
        clicked=set(data["clicked"]),
        und=int(data["undetected"]),
        n=int(data["n_holds"]),
    )
    sequences[video] = hand_move_sequence(video)
    if number % 10 == 0 or number == len(baseline["per_video"]):
        print(f"loaded {number}/{len(baseline['per_video'])}", flush=True)


videos = list(records)
q = dict(iph.BASE, thr=20.0)


def unique(values):
    return list(dict.fromkeys(values))


def touched_holds(rec, video: str, k: int) -> list:
    by_string = {str(key): key for key in rec.hv}
    result = []
    for target in sequences[video]:
        if len(result) >= k:
            break
        key = by_string.get(str(target))
        if key is not None and key not in result and key not in rec.start:
            result.append(key)
    return result


def majority_select(
    rec,
    video: str,
    *,
    k: int = 4,
    xmax: float | None = 0.3,
    single_start_votes: int = 1,
    add_touched: bool = False,
):
    start_keys = list(rec.start)
    if single_start_votes == 1:
        start_keys = unique(start_keys)
    touched = touched_holds(rec, video, k)
    colour_keys = [key for key in start_keys + touched if key in rec.lc]
    colours = [rec.lc[key] for key in colour_keys]
    refs = []
    chosen_key = None
    if colours:
        votes = [sum(1 for other in colours if iph.same(colour, other, q)) for colour in colours]
        chosen = max(range(len(colours)), key=lambda idx: (votes[idx], -idx))
        refs = [colours[chosen]]
        chosen_key = colour_keys[chosen]
    start_centers = [rec.cen[str(key)] for key in rec.start if str(key) in rec.cen]
    center_x = (
        sum(center[0] for center in start_centers) / len(start_centers)
        if start_centers
        else None
    )

    def near(key):
        return (
            xmax is None
            or center_x is None
            or (
                str(key) in rec.cen
                and abs(rec.cen[str(key)][0] - center_x) <= xmax
            )
        )

    keep = {
        key
        for key in rec.hv
        if key in rec.lc
        and refs
        and any(iph.same(rec.lc[key], ref, q) for ref in refs)
        and near(key)
    }
    keep |= set(rec.start)
    if add_touched:
        keep |= set(touched)
    keep |= {
        volume
        for volume, on in rec.vol.items()
        if volume in rec.hv and on & keep
    }
    selected = {
        rec.idx[str(key)] for key in keep if str(key) in rec.idx
    }
    return selected, {
        "refs": refs,
        "chosen_key": chosen_key,
        "touched": touched,
        "center_x": center_x,
    }


def base_select(rec, xmax: float | None):
    selected = iph.select(rec, dict(iph.BASE, xmax=xmax))
    refs = [rec.lc[key] for key in rec.start if key in rec.lc]
    agree = [
        ref
        for i, ref in enumerate(refs)
        if any(iph.same(ref, other, q) for j, other in enumerate(refs) if j != i)
    ]
    refs = agree or refs
    centers = [rec.cen[str(key)] for key in rec.start if str(key) in rec.cen]
    center_x = sum(center[0] for center in centers) / len(centers) if centers else None
    return selected, {"refs": refs, "center_x": center_x}


methods = {
    "baseline": lambda rec, video: base_select(rec, None),
    "corridor_0.3": lambda rec, video: base_select(rec, 0.3),
    "majority_k4_start1": lambda rec, video: majority_select(
        rec, video, single_start_votes=1
    ),
    "majority_k4_start2": lambda rec, video: majority_select(
        rec, video, single_start_votes=2
    ),
    "majority_k4_start1_add": lambda rec, video: majority_select(
        rec, video, single_start_votes=1, add_touched=True
    ),
    "majority_k4_start2_add": lambda rec, video: majority_select(
        rec, video, single_start_votes=2, add_touched=True
    ),
}


def counts(subset, selector):
    human = found = selected_count = 0
    for video in subset:
        rec = records[video]
        selected, _ = selector(rec, video)
        human += len(rec.clicked) + rec.und
        found += len(rec.clicked & selected)
        selected_count += len(selected)
    return human, found, selected_count


def metrics(subset, selector):
    human, found, selected_count = counts(subset, selector)
    recall = found / human if human else 0.0
    precision = found / selected_count if selected_count else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {
        "videos": len(subset),
        "human": human,
        "true_positive": found,
        "selected": selected_count,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "mean_list": selected_count / len(subset) if subset else 0.0,
    }


overall = {name: metrics(videos, selector) for name, selector in methods.items()}


# Corrected start analysis: unique physical holds, separated by single/dual starts.
start_rows = []
for video in videos:
    rec = records[video]
    start_unique = unique(rec.start)
    start_indices = [rec.idx[str(key)] for key in start_unique if str(key) in rec.idx]
    contact_indices = [rec.idx[str(key)] for key in rec.start if str(key) in rec.idx]
    start_rows.append(
        {
            "video": video,
            "type": "single" if len(start_unique) == 1 else "dual",
            "unique_total": len(start_indices),
            "unique_correct": sum(index in rec.clicked for index in start_indices),
            "contact_total": len(contact_indices),
            "contact_correct": sum(index in rec.clicked for index in contact_indices),
        }
    )


start_summary = {}
for start_type in ("single", "dual"):
    rows = [row for row in start_rows if row["type"] == start_type]
    start_summary[start_type] = {
        "videos": len(rows),
        "unique_hold_outcomes": dict(
            sorted(Counter(f"{row['unique_correct']}/{row['unique_total']}" for row in rows).items())
        ),
        "hand_contact_outcomes": dict(
            sorted(Counter(f"{row['contact_correct']}/{row['contact_total']}" for row in rows).items())
        ),
    }

start_row_by_video = {row["video"]: row for row in start_rows}
start_subsets = {
    "single": [row["video"] for row in start_rows if row["type"] == "single"],
    "dual": [row["video"] for row in start_rows if row["type"] == "dual"],
    "all_unique_starts_correct": [
        row["video"]
        for row in start_rows
        if row["unique_correct"] == row["unique_total"]
    ],
    "at_least_one_unique_start_wrong": [
        row["video"]
        for row in start_rows
        if row["unique_correct"] < row["unique_total"]
    ],
}
start_metrics = {
    subset_name: {
        method_name: metrics(subset, selector)
        for method_name, selector in methods.items()
    }
    for subset_name, subset in start_subsets.items()
}

vote_comparison = {
    "selected_list_changed_videos": [],
    "chosen_reference_changed_videos": [],
    "single_start_selected_list_changed_videos": [],
    "effective_unique_touched_before_k4": dict(
        sorted(
            Counter(
                str(len(touched_holds(records[video], video, 4))) for video in videos
            ).items(),
            key=lambda item: int(item[0]),
        )
    ),
}
for video in videos:
    rec = records[video]
    selected1, info1 = majority_select(rec, video, single_start_votes=1)
    selected2, info2 = majority_select(rec, video, single_start_votes=2)
    if selected1 != selected2:
        vote_comparison["selected_list_changed_videos"].append(video)
        if start_row_by_video[video]["type"] == "single":
            vote_comparison["single_start_selected_list_changed_videos"].append(video)
    if info1["chosen_key"] != info2["chosen_key"]:
        vote_comparison["chosen_reference_changed_videos"].append(video)


# Per-colour and grouped colour precision/recall for every operating method.
colour_group_defs = {
    "vivid": ["빨강", "핑크", "보라", "주황", "노랑"],
    "blue_green": ["파랑", "초록", "연두"],
    "dark": ["검정", "흰색"],
}
individual_colours = sorted({records[video].c for video in videos})
colour_metrics = {"individual": {}, "groups": {}}
for colour in individual_colours:
    subset = [video for video in videos if records[video].c == colour]
    colour_metrics["individual"][colour] = {
        name: metrics(subset, selector) for name, selector in methods.items()
    }
for group_name, colours in colour_group_defs.items():
    subset = [video for video in videos if records[video].c in colours]
    colour_metrics["groups"][group_name] = {
        name: metrics(subset, selector) for name, selector in methods.items()
    }


def fp_kind(rec, index, info):
    inverse = {value: key for key, value in rec.idx.items()}
    string_key = inverse[index]
    key = next((candidate for candidate in rec.hv if str(candidate) == string_key), None)
    if key in rec.start:
        return "wrong_start_hold"
    if key in rec.vol:
        return "volume"
    colour = rec.lc.get(key)
    refs = info.get("refs", [])
    if colour is None or not refs:
        return "colour_missing"
    if colour[1] < 12 and any(ref[1] < 12 for ref in refs):
        return "achromatic"
    chromatic_refs = [ref for ref in refs if ref[1] >= 12]
    if colour[1] >= 12 and chromatic_refs:
        distance = min(iph.hue_d(colour[2], ref[2]) for ref in chromatic_refs)
        return "chromatic_hue_0_8" if distance < 8 else "chromatic_hue_8_20"
    return "chromaticity_mismatch"


def fn_kind(rec, index, info, method_name):
    inverse = {value: key for key, value in rec.idx.items()}
    string_key = inverse[index]
    key = next((candidate for candidate in rec.hv if str(candidate) == string_key), None)
    colour = rec.lc.get(key)
    refs = info.get("refs", [])
    if key is None:
        return "not_in_global_holds"
    if colour is None:
        return "colour_missing"
    if not refs:
        return "reference_colour_missing"
    colour_match = any(iph.same(colour, ref, q) for ref in refs)
    center_x = info.get("center_x")
    if colour_match and method_name != "baseline" and center_x is not None and string_key in rec.cen:
        if abs(rec.cen[string_key][0] - center_x) > 0.3:
            return "distance_filtered"
    if colour[1] >= 12:
        chromatic_refs = [ref for ref in refs if ref[1] >= 12]
        if not chromatic_refs:
            return "chromaticity_mismatch"
        distance = min(iph.hue_d(colour[2], ref[2]) for ref in chromatic_refs)
        return "chromatic_hue_20_40" if distance <= 40 else "chromatic_hue_over_40"
    achromatic_refs = [ref for ref in refs if ref[1] < 12]
    if not achromatic_refs:
        return "chromaticity_mismatch"
    return "achromatic_lightness_over_25"


error_types = {}
for method_name, selector in methods.items():
    fp = Counter()
    fn = Counter()
    undetected = 0
    far_fp = 0
    fp_total = 0
    for video in videos:
        rec = records[video]
        selected, info = selector(rec, video)
        false_positive = selected - rec.clicked
        false_negative = rec.clicked - selected
        fp.update(fp_kind(rec, index, info) for index in false_positive)
        fn.update(fn_kind(rec, index, info, method_name) for index in false_negative)
        fp_total += len(false_positive)
        undetected += rec.und
        center_x = info.get("center_x")
        if center_x is not None:
            inverse = {value: key for key, value in rec.idx.items()}
            for index in false_positive:
                key = inverse[index]
                if key in rec.cen and abs(rec.cen[key][0] - center_x) > 0.3:
                    far_fp += 1
    error_types[method_name] = {
        "false_positive_total": fp_total,
        "false_positive": dict(fp.most_common()),
        "false_positive_farther_than_0.3": far_fp,
        "false_negative_detected_total": sum(fn.values()),
        "false_negative_detected": dict(fn.most_common()),
        "false_negative_undetected": undetected,
    }


# Distance-threshold precision/recall curves for baseline and the two K=4 vote assumptions.
x_values = [None, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0]
curve_selectors = {
    "baseline": lambda xmax: (
        lambda rec, video: base_select(rec, xmax)
    ),
    "majority_k4_start1": lambda xmax: (
        lambda rec, video: majority_select(
            rec, video, xmax=xmax, single_start_votes=1
        )
    ),
    "majority_k4_start2": lambda xmax: (
        lambda rec, video: majority_select(
            rec, video, xmax=xmax, single_start_votes=2
        )
    ),
}
curve_rows = []
for curve_name, make_selector in curve_selectors.items():
    for xmax in x_values:
        row = metrics(videos, make_selector(xmax))
        curve_rows.append({"curve": curve_name, "xmax": xmax, **row})


with (CACHE / "recovery_pr_curve.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0]))
    writer.writeheader()
    writer.writerows(curve_rows)


with (CACHE / "recovery_colour_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    fieldnames = ["scope", "colour", "method", "videos", "recall", "precision", "f1", "mean_list"]
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    for scope in ("individual", "groups"):
        for colour, method_rows in colour_metrics[scope].items():
            for method, row in method_rows.items():
                writer.writerow(
                    {
                        "scope": scope,
                        "colour": colour,
                        "method": method,
                        **{key: row[key] for key in fieldnames[3:]},
                    }
                )


def draw_pr_curve(rows, output: Path):
    width, height = 1200, 800
    left, right, top, bottom = 110, 60, 70, 100
    image = np.full((height, width, 3), 255, np.uint8)
    plot_width = width - left - right
    plot_height = height - top - bottom

    def point(recall, precision):
        x = int(left + recall * plot_width)
        y = int(top + (1 - precision) * plot_height)
        return x, y

    for tick in np.linspace(0, 1, 11):
        x, _ = point(float(tick), 0)
        _, y = point(0, float(tick))
        cv2.line(image, (x, top), (x, height - bottom), (230, 230, 230), 1)
        cv2.line(image, (left, y), (width - right, y), (230, 230, 230), 1)
        cv2.putText(image, f"{tick:.1f}", (x - 18, height - bottom + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(image, f"{tick:.1f}", (left - 55, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.rectangle(image, (left, top), (width - right, height - bottom), (20, 20, 20), 2)
    cv2.putText(image, "Recall", (width // 2 - 45, height - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, "Precision", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, "Problem-hold precision-recall (distance threshold sweep)", (245, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (20, 20, 20), 2, cv2.LINE_AA)
    colours = {
        "baseline": (70, 70, 220),
        "majority_k4_start1": (50, 160, 50),
        "majority_k4_start2": (220, 130, 30),
    }
    legend_y = 92
    for name, colour in colours.items():
        selected_rows = [row for row in rows if row["curve"] == name]
        selected_rows.sort(key=lambda row: row["recall"])
        points = [point(row["recall"], row["precision"]) for row in selected_rows]
        if len(points) >= 2:
            cv2.polylines(image, [np.asarray(points, np.int32)], False, colour, 3, cv2.LINE_AA)
        for row, pt in zip(selected_rows, points):
            if row["xmax"] == 0.3:
                cv2.circle(image, pt, 7, colour, -1, cv2.LINE_AA)
        cv2.line(image, (width - 445, legend_y), (width - 395, legend_y), colour, 4, cv2.LINE_AA)
        cv2.putText(image, name, (width - 380, legend_y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 1, cv2.LINE_AA)
        legend_y += 34
    cv2.putText(image, "Filled circle: xmax=0.3", (width - 445, legend_y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(output), image)


draw_pr_curve(curve_rows, CACHE / "recovery_pr_curve.png")


result = {
    "overall": overall,
    "start_analysis": start_summary,
    "start_metrics": start_metrics,
    "vote_comparison": vote_comparison,
    "sequence_lengths": {
        "median": float(np.median([len(sequences[video]) for video in videos])),
        "min": min(len(sequences[video]) for video in videos),
        "max": max(len(sequences[video]) for video in videos),
        "fewer_than_4": sum(len(sequences[video]) < 4 for video in videos),
    },
    "colour_metrics": colour_metrics,
    "error_types": error_types,
    "pr_curve": curve_rows,
}
(CACHE / "recovery_followup.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)


summary = {
    "overall": overall,
    "start_analysis": start_summary,
    "start_metrics": start_metrics,
    "vote_comparison": vote_comparison,
    "sequence_lengths": result["sequence_lengths"],
    "colour_groups": colour_metrics["groups"],
    "error_types": error_types,
    "outputs": {
        "json": str(CACHE / "recovery_followup.json"),
        "colour_csv": str(CACHE / "recovery_colour_metrics.csv"),
        "pr_csv": str(CACHE / "recovery_pr_curve.csv"),
        "pr_png": str(CACHE / "recovery_pr_curve.png"),
    },
}
print(json.dumps(summary, ensure_ascii=True, indent=2))
