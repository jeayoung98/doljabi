from __future__ import annotations

from collections import Counter, defaultdict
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


iph = module_from(EXP_DIR / "improve_problem_holds.py", "improve_problem_holds_rank")
q = dict(iph.BASE, thr=20.0)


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


def unique(values):
    return list(dict.fromkeys(values))


records = {}
sequences = {}
for number, (video, data) in enumerate(baseline["per_video"].items(), 1):
    bundle_holds = load_json(OUT_DIR / video / "holds.json")
    index = {str(hold["hold_id"]): idx for idx, hold in enumerate(bundle_holds)}
    inverse = {idx: key for key, idx in index.items()}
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
        inverse=inverse,
        hold_meta={str(hold["hold_id"]): hold for hold in bundle_holds},
        cen={key: tuple(value) for key, value in data["centers"].items()},
        clicked=set(data["clicked"]),
        und=int(data["undetected"]),
        n=int(data["n_holds"]),
    )
    sequences[video] = hand_move_sequence(video)
    if number % 10 == 0 or number == len(baseline["per_video"]):
        print(f"loaded {number}/{len(baseline['per_video'])}", flush=True)


videos = list(records)


def touched_holds(rec, video: str, k: int = 4) -> list:
    by_string = {str(key): key for key in rec.hv}
    result = []
    for target in sequences[video]:
        if len(result) >= k:
            break
        key = by_string.get(str(target))
        if key is not None and key not in result and key not in rec.start:
            result.append(key)
    return result


def agreed_refs(rec):
    refs = [rec.lc[key] for key in rec.start if key in rec.lc]
    agree = [
        ref
        for i, ref in enumerate(refs)
        if any(iph.same(ref, other, q) for j, other in enumerate(refs) if j != i)
    ]
    return agree or refs


def majority_ref(rec, video: str):
    keys = unique(rec.start) + touched_holds(rec, video, 4)
    keys = [key for key in keys if key in rec.lc]
    if not keys:
        return [], None
    colours = [rec.lc[key] for key in keys]
    votes = [sum(1 for other in colours if iph.same(colour, other, q)) for colour in colours]
    chosen = max(range(len(colours)), key=lambda idx: (votes[idx], -idx))
    return [colours[chosen]], keys[chosen]


def route_select(rec, refs, start_keys, xmax, extra=()):
    centers = [rec.cen[str(key)] for key in start_keys if str(key) in rec.cen]
    center_x = sum(center[0] for center in centers) / len(centers) if centers else None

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
    keep |= set(start_keys)
    keep |= set(extra)
    keep |= {
        volume
        for volume, on in rec.vol.items()
        if volume in rec.hv and on & keep
    }
    return {rec.idx[str(key)] for key in keep if str(key) in rec.idx}


def fixed_selection(method: str, video: str):
    rec = records[video]
    if method == "baseline":
        return iph.select(rec, iph.BASE)
    if method == "corridor":
        return iph.select(rec, dict(iph.BASE, xmax=0.3))
    refs, _ = majority_ref(rec, video)
    touched = touched_holds(rec, video, 4)
    return route_select(
        rec,
        refs,
        unique(rec.start),
        0.3,
        touched if method == "majority_add" else (),
    )


def selection_metrics(selection: dict[str, set[int]], subset=None):
    subset = videos if subset is None else subset
    human = found = selected = 0
    for video in subset:
        rec = records[video]
        chosen = selection[video]
        human += len(rec.clicked) + rec.und
        found += len(rec.clicked & chosen)
        selected += len(chosen)
    recall = found / human if human else 0.0
    precision = found / selected if selected else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {
        "videos": len(subset),
        "human": human,
        "true_positive": found,
        "selected": selected,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "mean_list": selected / len(subset) if subset else 0.0,
    }


fixed = {
    method: {video: fixed_selection(method, video) for video in videos}
    for method in ("baseline", "corridor", "majority", "majority_add")
}
fixed_metrics = {method: selection_metrics(selection) for method, selection in fixed.items()}


# Oracle upper bounds for correcting wrong starts.
oracle = {name: {} for name in ("drop_wrong_start", "repair_with_first_true_touch", "true_route_colour")}
for video in videos:
    rec = records[video]
    correct_starts = [
        key
        for key in unique(rec.start)
        if str(key) in rec.idx and rec.idx[str(key)] in rec.clicked
    ]
    refs = [rec.lc[key] for key in correct_starts if key in rec.lc]
    oracle["drop_wrong_start"][video] = route_select(rec, refs, correct_starts, 0.3)

    repaired = list(correct_starts)
    if not repaired:
        for key in touched_holds(rec, video, 20):
            if str(key) in rec.idx and rec.idx[str(key)] in rec.clicked:
                repaired.append(key)
                break
    repaired_refs = [rec.lc[key] for key in repaired if key in rec.lc]
    oracle["repair_with_first_true_touch"][video] = route_select(rec, repaired_refs, repaired, 0.3)

    true_keys = [
        next((key for key in rec.hv if str(key) == rec.inverse[index]), None)
        for index in sorted(rec.clicked)
    ]
    true_keys = [key for key in true_keys if key is not None and key in rec.lc]
    if true_keys:
        true_colours = [rec.lc[key] for key in true_keys]
        votes = [sum(1 for other in true_colours if iph.same(colour, other, q)) for colour in true_colours]
        chosen = max(range(len(true_keys)), key=lambda idx: (votes[idx], -idx))
        true_ref = [true_colours[chosen]]
    else:
        true_ref = []
    anchor = correct_starts or repaired or unique(rec.start)
    oracle["true_route_colour"][video] = route_select(rec, true_ref, anchor, 0.3)


oracle_metrics = {name: selection_metrics(selection) for name, selection in oracle.items()}


def colour_distance(colour, refs):
    if colour is None or not refs:
        return 1.5
    values = []
    for ref in refs:
        if colour[1] >= 12 and ref[1] >= 12:
            values.append(iph.hue_d(colour[2], ref[2]) / 180.0)
        elif colour[1] < 12 and ref[1] < 12:
            values.append(abs(colour[0] - ref[0]) / 100.0)
        else:
            values.append(1.0)
    return min(values)


FEATURE_NAMES = [
    "colour_known",
    "baseline_colour_match",
    "majority_colour_match",
    "baseline_colour_distance",
    "majority_colour_distance",
    "chroma",
    "lightness",
    "achromatic",
    "dx_start",
    "dy_start",
    "radius_start",
    "inside_x03",
    "above_start",
    "detector_confidence",
    "bundle_confidence",
    "temporal_support",
    "hold_width",
    "hold_height",
    "hold_area",
    "is_start",
    "is_volume",
    "touched_first4",
    "touch_order_score",
    "distance_to_touched",
    "same_colour_local_density",
    "baseline_match_x_inside",
    "majority_match_x_inside",
    "single_start",
]


rows_by_video = {}
for video in videos:
    rec = records[video]
    baseline_refs = agreed_refs(rec)
    majority_refs, _ = majority_ref(rec, video)
    touched = touched_holds(rec, video, 4)
    touched_order = {key: index for index, key in enumerate(touched)}
    start_centers = [rec.cen[str(key)] for key in rec.start if str(key) in rec.cen]
    start_x = sum(center[0] for center in start_centers) / len(start_centers) if start_centers else 0.0
    start_y = sum(center[1] for center in start_centers) / len(start_centers) if start_centers else 0.5
    touched_centers = [rec.cen[str(key)] for key in touched if str(key) in rec.cen]
    volume_members = set().union(*rec.vol.values()) if rec.vol else set()
    video_rows = []
    for key in rec.hv:
        string_key = str(key)
        if string_key not in rec.idx or string_key not in rec.cen:
            continue
        index = rec.idx[string_key]
        colour = rec.lc.get(key)
        baseline_match = float(colour is not None and any(iph.same(colour, ref, q) for ref in baseline_refs))
        majority_match = float(colour is not None and any(iph.same(colour, ref, q) for ref in majority_refs))
        center = rec.cen[string_key]
        dx, dy = abs(center[0] - start_x), center[1] - start_y
        radius = math.hypot(dx, dy)
        if touched_centers:
            distance_to_touched = min(math.hypot(center[0] - x, center[1] - y) for x, y in touched_centers)
        else:
            distance_to_touched = 2.0
        local_density = 0
        if colour is not None:
            for other_key, other_colour in rec.lc.items():
                other_string = str(other_key)
                if other_key == key or other_string not in rec.cen:
                    continue
                other_center = rec.cen[other_string]
                if math.hypot(center[0] - other_center[0], center[1] - other_center[1]) <= 0.35 and iph.same(colour, other_colour, q):
                    local_density += 1
        geometry = rec.hv[key]
        confidence = float(geometry[4]) if len(geometry) > 4 else 0.0
        hold_meta = rec.hold_meta.get(string_key, {})
        bundle_confidence = float(hold_meta.get("confidence") or 0.0)
        temporal_support = float(hold_meta.get("support") or 0.0)
        width = float(geometry[2]) if len(geometry) > 2 else 0.0
        height = float(geometry[3]) if len(geometry) > 3 else 0.0
        features = [
            float(colour is not None),
            baseline_match,
            majority_match,
            colour_distance(colour, baseline_refs),
            colour_distance(colour, majority_refs),
            (colour[1] / 100.0) if colour is not None else 0.0,
            (colour[0] / 100.0) if colour is not None else 0.0,
            float(colour is not None and colour[1] < 12),
            min(dx, 2.0),
            max(-1.5, min(1.5, dy)),
            min(radius, 2.5),
            float(dx <= 0.3),
            float(dy < 0),
            confidence,
            bundle_confidence,
            temporal_support,
            width,
            height,
            width * height,
            float(key in rec.start),
            float(key in rec.vol or key in volume_members),
            float(key in touched_order),
            (1.0 / (1 + touched_order[key])) if key in touched_order else 0.0,
            min(distance_to_touched, 2.5),
            min(local_density, 20) / 20.0,
            baseline_match * float(dx <= 0.3),
            majority_match * float(dx <= 0.3),
            float(len(unique(rec.start)) == 1),
        ]
        video_rows.append(
            {
                "video": video,
                "index": index,
                "key": string_key,
                "label": int(index in rec.clicked),
                "features": features,
            }
        )
    rows_by_video[video] = video_rows


def matrix(subset):
    rows = [row for video in subset for row in rows_by_video[video]]
    return (
        np.asarray([row["features"] for row in rows], np.float64),
        np.asarray([row["label"] for row in rows], np.float64),
        rows,
    )


def fit_logistic(train_videos, l2=0.08):
    x, y, _ = matrix(train_videos)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    z = np.c_[np.ones(len(x)), (x - mean) / std]
    beta = np.zeros(z.shape[1], np.float64)
    positive = max(y.sum(), 1.0)
    negative = max(len(y) - positive, 1.0)
    sample_weight = np.where(y > 0.5, negative / positive, 1.0)
    reg = np.r_[0.0, np.full(z.shape[1] - 1, l2)]
    normalizer = sample_weight.sum()
    for _ in range(35):
        logits = np.clip(z @ beta, -30, 30)
        probability = 1.0 / (1.0 + np.exp(-logits))
        gradient = z.T @ ((probability - y) * sample_weight) / normalizer + reg * beta
        curvature = probability * (1.0 - probability) * sample_weight
        hessian = (z.T @ (z * curvature[:, None])) / normalizer + np.diag(reg + 1e-6)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        beta -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return mean, std, beta


def predict(model, subset):
    mean, std, beta = model
    x, y, rows = matrix(subset)
    z = np.c_[np.ones(len(x)), (x - mean) / std]
    logits = np.clip(z @ beta, -30, 30)
    probability = 1.0 / (1.0 + np.exp(-logits))
    return probability, y, rows


def human_total(subset):
    return sum(len(records[video].clicked) + records[video].und for video in subset)


def metric_from_binary(subset, rows, keep):
    found = int(sum(row["label"] for row, selected in zip(rows, keep) if selected))
    selected = int(np.sum(keep))
    human = human_total(subset)
    recall = found / human if human else 0.0
    precision = found / selected if selected else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return human, found, selected, recall, precision, f1


def best_threshold(subset, scores, rows, objective, recall_floor=0.0):
    order = np.argsort(-scores)
    ordered_scores = scores[order]
    ordered_labels = np.asarray([rows[index]["label"] for index in order], np.int64)
    cumulative = np.cumsum(ordered_labels)
    human = human_total(subset)
    best = None
    for end in range(len(order)):
        if end + 1 < len(order) and ordered_scores[end + 1] == ordered_scores[end]:
            continue
        found = int(cumulative[end])
        selected = end + 1
        recall = found / human
        precision = found / selected
        f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
        if objective == "f1":
            value = (f1, precision, recall)
        else:
            if recall + 1e-12 < recall_floor:
                continue
            value = (precision, f1, -selected)
        threshold = ordered_scores[end] - 1e-12
        if best is None or value > best[0]:
            best = (value, threshold)
    if best is None:
        return -1.0
    return float(best[1])


def best_topk(subset, scores, rows, objective, recall_floor=0.0):
    by_video = defaultdict(list)
    for score, row in zip(scores, rows):
        by_video[row["video"]].append((float(score), row))
    best = None
    for k in range(1, 41):
        selected_rows = []
        for video in subset:
            selected_rows.extend(row for _, row in sorted(by_video[video], key=lambda item: item[0], reverse=True)[:k])
        found = sum(row["label"] for row in selected_rows)
        selected = len(selected_rows)
        human = human_total(subset)
        recall = found / human
        precision = found / selected if selected else 0.0
        f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
        if objective == "f1":
            value = (f1, precision, recall)
        else:
            if recall + 1e-12 < recall_floor:
                continue
            value = (precision, f1, -selected)
        if best is None or value > best[0]:
            best = (value, k)
    return best[1] if best is not None else 40


def topk_keep(subset, scores, rows, k):
    by_video = defaultdict(list)
    for index, (score, row) in enumerate(zip(scores, rows)):
        by_video[row["video"]].append((float(score), index))
    keep = np.zeros(len(rows), bool)
    for video in subset:
        for _, index in sorted(by_video[video], reverse=True)[:k]:
            keep[index] = True
    return keep


def cross_validate(split_kind: str):
    groups = sorted({records[video].g for video in videos}, key=lambda value: "null" if value is None else value)
    if split_kind == "logo":
        splits = [
            (
                [video for video in videos if records[video].g != group],
                [video for video in videos if records[video].g == group],
            )
            for group in groups
        ]
    else:
        fold_of = {group: index % 2 for index, group in enumerate(groups)}
        fold_videos = [[video for video in videos if fold_of[records[video].g] == fold] for fold in (0, 1)]
        splits = [(fold_videos[0], fold_videos[1]), (fold_videos[1], fold_videos[0])]

    totals = {
        name: [0, 0, 0]
        for name in ("threshold_f1", "threshold_recall_floor", "topk_f1", "topk_recall_floor")
    }
    choices = defaultdict(list)
    out_of_fold = []
    for split_index, (train, test) in enumerate(splits):
        model = fit_logistic(train)
        train_scores, _, train_rows = predict(model, train)
        test_scores, _, test_rows = predict(model, test)
        baseline_train_recall = selection_metrics(fixed["baseline"], train)["recall"]

        threshold_f1 = best_threshold(train, train_scores, train_rows, "f1")
        threshold_floor = best_threshold(
            train, train_scores, train_rows, "recall_floor", baseline_train_recall
        )
        k_f1 = best_topk(train, train_scores, train_rows, "f1")
        k_floor = best_topk(
            train, train_scores, train_rows, "recall_floor", baseline_train_recall
        )
        choices["threshold_f1"].append(threshold_f1)
        choices["threshold_recall_floor"].append(threshold_floor)
        choices["topk_f1"].append(k_f1)
        choices["topk_recall_floor"].append(k_floor)

        keep_sets = {
            "threshold_f1": test_scores >= threshold_f1,
            "threshold_recall_floor": test_scores >= threshold_floor,
            "topk_f1": topk_keep(test, test_scores, test_rows, k_f1),
            "topk_recall_floor": topk_keep(test, test_scores, test_rows, k_floor),
        }
        for name, keep in keep_sets.items():
            human, found, selected, *_ = metric_from_binary(test, test_rows, keep)
            totals[name][0] += human
            totals[name][1] += found
            totals[name][2] += selected
        for score, row in zip(test_scores, test_rows):
            out_of_fold.append({"score": float(score), **row})

    metrics_out = {}
    for name, (human, found, selected) in totals.items():
        recall = found / human
        precision = found / selected
        f1 = 2 * recall * precision / (recall + precision)
        metrics_out[name] = {
            "human": human,
            "true_positive": found,
            "selected": selected,
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "mean_list": selected / len(videos),
            "choices": choices[name],
        }
    return metrics_out, out_of_fold


def hybrid_train_choice(subset, scores, rows, mode, recall_target=0.0):
    base_found = base_selected = 0
    extras = []
    for score, row in zip(scores, rows):
        is_base = row["index"] in fixed["majority"][row["video"]]
        if is_base:
            base_selected += 1
            base_found += row["label"]
        else:
            extras.append((float(score), row))
    human = human_total(subset)
    if mode.startswith("threshold"):
        extras.sort(key=lambda item: item[0], reverse=True)
        candidates = [(float("inf"), base_found, base_selected)]
        found, selected = base_found, base_selected
        for index, (score, row) in enumerate(extras):
            found += row["label"]
            selected += 1
            if index + 1 == len(extras) or extras[index + 1][0] != score:
                candidates.append((score - 1e-12, found, selected))
        best = None
        for threshold, found, selected in candidates:
            recall = found / human
            precision = found / selected if selected else 0.0
            f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
            if mode == "threshold_f1":
                value = (f1, precision, recall)
            else:
                if recall + 1e-12 < recall_target:
                    continue
                value = (precision, f1, -selected)
            if best is None or value > best[0]:
                best = (value, threshold)
        return best[1] if best is not None else -1.0

    by_video = defaultdict(list)
    for score, row in extras:
        by_video[row["video"]].append((score, row))
    best = None
    for k in range(0, 16):
        found, selected = base_found, base_selected
        for video in subset:
            chosen = sorted(by_video[video], key=lambda item: item[0], reverse=True)[:k]
            found += sum(row["label"] for _, row in chosen)
            selected += len(chosen)
        recall = found / human
        precision = found / selected if selected else 0.0
        f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
        if mode == "topk_f1":
            value = (f1, precision, recall)
        else:
            if recall + 1e-12 < recall_target:
                continue
            value = (precision, f1, -selected)
        if best is None or value > best[0]:
            best = (value, k)
    return best[1] if best is not None else 15


def hybrid_test_keep(subset, scores, rows, mode, choice):
    keep = np.zeros(len(rows), bool)
    by_video = defaultdict(list)
    for index, (score, row) in enumerate(zip(scores, rows)):
        is_base = row["index"] in fixed["majority"][row["video"]]
        if is_base:
            keep[index] = True
        else:
            by_video[row["video"]].append((float(score), index))
            if mode.startswith("threshold") and score >= choice:
                keep[index] = True
    if mode.startswith("topk"):
        for video in subset:
            for _, index in sorted(by_video[video], reverse=True)[: int(choice)]:
                keep[index] = True
    return keep


def cross_validate_hybrid(split_kind: str):
    groups = sorted({records[video].g for video in videos}, key=lambda value: "null" if value is None else value)
    if split_kind == "logo":
        splits = [
            (
                [video for video in videos if records[video].g != group],
                [video for video in videos if records[video].g == group],
            )
            for group in groups
        ]
    else:
        fold_of = {group: index % 2 for index, group in enumerate(groups)}
        fold_videos = [[video for video in videos if fold_of[records[video].g] == fold] for fold in (0, 1)]
        splits = [(fold_videos[0], fold_videos[1]), (fold_videos[1], fold_videos[0])]

    specs = [("threshold_f1", None), ("topk_f1", None)]
    for margin in (0.0, 0.01, 0.02, 0.03, 0.05):
        specs.append((f"threshold_floor_plus_{int(margin * 100)}pp", margin))
        specs.append((f"topk_floor_plus_{int(margin * 100)}pp", margin))
    totals = {name: [0, 0, 0] for name, _ in specs}
    choices = defaultdict(list)
    for train, test in splits:
        model = fit_logistic(train)
        train_scores, _, train_rows = predict(model, train)
        test_scores, _, test_rows = predict(model, test)
        baseline_recall = selection_metrics(fixed["baseline"], train)["recall"]
        for name, margin in specs:
            if name == "threshold_f1":
                mode, target = "threshold_f1", 0.0
            elif name == "topk_f1":
                mode, target = "topk_f1", 0.0
            elif name.startswith("threshold"):
                mode, target = "threshold_floor", min(0.99, baseline_recall + margin)
            else:
                mode, target = "topk_floor", min(0.99, baseline_recall + margin)
            choice = hybrid_train_choice(train, train_scores, train_rows, mode, target)
            choices[name].append(choice)
            keep = hybrid_test_keep(test, test_scores, test_rows, mode, choice)
            human, found, selected, *_ = metric_from_binary(test, test_rows, keep)
            totals[name][0] += human
            totals[name][1] += found
            totals[name][2] += selected
    output = {}
    for name, (human, found, selected) in totals.items():
        recall = found / human
        precision = found / selected
        f1 = 2 * recall * precision / (recall + precision)
        output[name] = {
            "human": human,
            "true_positive": found,
            "selected": selected,
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "mean_list": selected / len(videos),
            "choices": choices[name],
        }
    return output


cv_2fold, oof_2fold = cross_validate("2fold")
cv_logo, oof_logo = cross_validate("logo")
hybrid_2fold = cross_validate_hybrid("2fold")
hybrid_logo = cross_validate_hybrid("logo")


def fixed_oof_hybrid_topk(oof_rows, k):
    selection = {video: set(fixed["majority"][video]) for video in videos}
    by_video = defaultdict(list)
    for row in oof_rows:
        if row["index"] not in selection[row["video"]]:
            by_video[row["video"]].append((row["score"], row["index"]))
    for video in videos:
        for _, index in sorted(by_video[video], reverse=True)[:k]:
            selection[video].add(index)
    return selection, selection_metrics(selection)


hybrid_fixed_oof = {}
hybrid_fixed_selections = {}
for extra_k in (1, 2, 3):
    selection, metric = fixed_oof_hybrid_topk(oof_logo, extra_k)
    hybrid_fixed_oof[f"add_top_{extra_k}"] = metric
    hybrid_fixed_selections[f"add_top_{extra_k}"] = selection


def group_bootstrap_difference(left_selection, right_selection, reps=5000, seed=11):
    groups = sorted({records[video].g for video in videos}, key=lambda value: "null" if value is None else value)
    by_group = {group: [video for video in videos if records[video].g == group] for group in groups}
    per_video = {}
    for video in videos:
        rec = records[video]
        per_video[video] = {}
        for name, selection in (("left", left_selection), ("right", right_selection)):
            chosen = selection[video]
            per_video[video][name] = (
                len(rec.clicked) + rec.und,
                len(rec.clicked & chosen),
                len(chosen),
            )
    rng = np.random.default_rng(seed)
    delta_recall, delta_precision = [], []
    for _ in range(reps):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        sample_videos = [video for group in sampled for video in by_group[group]]
        values = {}
        for name in ("left", "right"):
            human = sum(per_video[video][name][0] for video in sample_videos)
            found = sum(per_video[video][name][1] for video in sample_videos)
            selected = sum(per_video[video][name][2] for video in sample_videos)
            values[name] = (found / human, found / selected)
        delta_recall.append(values["right"][0] - values["left"][0])
        delta_precision.append(values["right"][1] - values["left"][1])
    left_point = selection_metrics(left_selection)
    right_point = selection_metrics(right_selection)
    return {
        "delta_recall_point": right_point["recall"] - left_point["recall"],
        "delta_precision_point": right_point["precision"] - left_point["precision"],
        "delta_recall_95": [float(np.quantile(delta_recall, 0.025)), float(np.quantile(delta_recall, 0.975))],
        "delta_precision_95": [float(np.quantile(delta_precision, 0.025)), float(np.quantile(delta_precision, 0.975))],
    }


majority_add_vs_baseline_bootstrap = group_bootstrap_difference(
    fixed["baseline"], fixed["majority_add"]
)
hybrid_top1_vs_baseline_bootstrap = group_bootstrap_difference(
    fixed["baseline"], hybrid_fixed_selections["add_top_1"]
)
hybrid_top2_vs_baseline_bootstrap = group_bootstrap_difference(
    fixed["baseline"], hybrid_fixed_selections["add_top_2"]
)
hybrid_top3_vs_baseline_bootstrap = group_bootstrap_difference(
    fixed["baseline"], hybrid_fixed_selections["add_top_3"]
)


# Diagnostic PR curve from leave-one-group-out predictions. Primary numbers above tune only on training groups.
oof_scores = np.asarray([row["score"] for row in oof_logo])
quantiles = np.linspace(0.0, 1.0, 101)
thresholds = sorted(set(float(value) for value in np.quantile(oof_scores, quantiles)), reverse=True)
pr_rows = []
for threshold in thresholds:
    keep = oof_scores >= threshold
    human, found, selected, recall, precision, f1 = metric_from_binary(videos, oof_logo, keep)
    pr_rows.append(
        {
            "threshold": threshold,
            "human": human,
            "true_positive": found,
            "selected": selected,
            "recall": recall,
            "precision": precision,
            "f1": f1,
        }
    )


with (CACHE / "recovery_rank_pr.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(pr_rows[0]))
    writer.writeheader()
    writer.writerows(pr_rows)


def draw_pr(rows, output):
    width, height = 1100, 760
    left, right, top, bottom = 100, 50, 70, 90
    image = np.full((height, width, 3), 255, np.uint8)
    pw, ph = width - left - right, height - top - bottom

    def pt(recall, precision):
        return int(left + recall * pw), int(top + (1 - precision) * ph)

    for tick in np.linspace(0, 1, 11):
        x, _ = pt(float(tick), 0)
        _, y = pt(0, float(tick))
        cv2.line(image, (x, top), (x, height - bottom), (230, 230, 230), 1)
        cv2.line(image, (left, y), (width - right, y), (230, 230, 230), 1)
        cv2.putText(image, f"{tick:.1f}", (x - 16, height - bottom + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(image, f"{tick:.1f}", (left - 50, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.rectangle(image, (left, top), (width - right, height - bottom), (20, 20, 20), 2)
    points = [pt(row["recall"], row["precision"]) for row in sorted(rows, key=lambda row: row["recall"])]
    cv2.polylines(image, [np.asarray(points, np.int32)], False, (180, 80, 20), 3, cv2.LINE_AA)
    fixed_points = {
        "baseline": fixed_metrics["baseline"],
        "majority+touch": fixed_metrics["majority_add"],
        "hybrid+top1": hybrid_fixed_oof["add_top_1"],
        "hybrid+top2": hybrid_fixed_oof["add_top_2"],
    }
    colours = {
        "baseline": (50, 50, 210),
        "majority+touch": (40, 150, 40),
        "hybrid+top1": (180, 80, 20),
        "hybrid+top2": (180, 40, 160),
    }
    for name, metric in fixed_points.items():
        point = pt(metric["recall"], metric["precision"])
        cv2.circle(image, point, 8, colours[name], -1, cv2.LINE_AA)
        label_dy = {
            "baseline": -8,
            "majority+touch": -18,
            "hybrid+top1": 8,
            "hybrid+top2": 25,
        }[name]
        cv2.putText(image, name, (point[0] + 10, point[1] + label_dy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colours[name], 2, cv2.LINE_AA)
    cv2.putText(image, "Precision", (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, "Leave-one-group-out hold ranker PR curve", (260, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, "Recall", (width // 2 - 35, height - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.imwrite(str(output), image)


draw_pr(pr_rows, CACHE / "recovery_rank_pr.png")


# Fit all data only to inspect feature directions; not used for reported cross-validation scores.
all_model = fit_logistic(videos)
coefficients = {
    name: float(value)
    for name, value in sorted(
        zip(FEATURE_NAMES, all_model[2][1:]), key=lambda item: abs(item[1]), reverse=True
    )
}


result = {
    "fixed_rules": fixed_metrics,
    "oracle_start": oracle_metrics,
    "ranker_2fold": cv_2fold,
    "ranker_logo": cv_logo,
    "hybrid_2fold": hybrid_2fold,
    "hybrid_logo": hybrid_logo,
    "hybrid_fixed_oof_topk": hybrid_fixed_oof,
    "majority_add_vs_baseline_group_bootstrap": majority_add_vs_baseline_bootstrap,
    "hybrid_top1_vs_baseline_group_bootstrap": hybrid_top1_vs_baseline_bootstrap,
    "hybrid_top2_vs_baseline_group_bootstrap": hybrid_top2_vs_baseline_bootstrap,
    "hybrid_top3_vs_baseline_group_bootstrap": hybrid_top3_vs_baseline_bootstrap,
    "feature_coefficients_all_data_diagnostic_only": coefficients,
    "dataset": {
        "videos": len(videos),
        "groups": len({records[video].g for video in videos}),
        "candidate_rows": sum(len(rows_by_video[video]) for video in videos),
        "positive_candidate_rows": sum(row["label"] for video in videos for row in rows_by_video[video]),
        "undetected_human_holds": sum(records[video].und for video in videos),
    },
    "outputs": {
        "pr_csv": str(CACHE / "recovery_rank_pr.csv"),
        "pr_png": str(CACHE / "recovery_rank_pr.png"),
    },
}
(CACHE / "recovery_rank_experiment.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=True, indent=2))
