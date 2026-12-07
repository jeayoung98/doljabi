from __future__ import annotations

from collections import defaultdict, deque
import contextlib
import io
import json
import math
from pathlib import Path
import runpy

import numpy as np
import torch
from torch import nn


CACHE = Path(r"C:\S15P31A203\.venv")
OUTPUT = CACHE / "recovery_relation_quick.json"
SEED = 17


with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(CACHE / "recovery_rank_experiment.py"))

extended = json.loads((CACHE / "recovery_extended_features.json").read_text(encoding="utf-8"))
videos = ns["videos"]
records = ns["records"]
rows_by_video = ns["rows_by_video"]
fixed = ns["fixed"]
iph = ns["iph"]
q = ns["q"]


def automatic_anchor_keys(video):
    rec = records[video]
    return list(dict.fromkeys(list(rec.start) + ns["touched_holds"](rec, video, 4)))


def row_maps(video):
    by_key = {row["key"]: row for row in rows_by_video[video]}
    by_index = {row["index"]: row for row in rows_by_video[video]}
    return by_key, by_index


def ext(video, key):
    return extended["per_video"].get(video, {}).get(str(key), [0.0] * 26)


def colour_distance(left, right):
    if left is None or right is None:
        return 1.5
    if left[1] >= 12 and right[1] >= 12:
        return abs((left[2] - right[2] + 180) % 360 - 180) / 180.0
    if left[1] < 12 and right[1] < 12:
        return abs(left[0] - right[0]) / 100.0
    return 1.0


def pair_feature(video, anchor, candidate):
    rec = records[video]
    ac = rec.cen.get(anchor["key"], (0.0, 0.0))
    cc = rec.cen.get(candidate["key"], (0.0, 0.0))
    dx, dy = cc[0] - ac[0], cc[1] - ac[1]
    distance = math.hypot(dx, dy)
    ak = next((key for key in rec.hv if str(key) == anchor["key"]), None)
    ck = next((key for key in rec.hv if str(key) == candidate["key"]), None)
    acolour = rec.lc.get(ak)
    ccolour = rec.lc.get(ck)
    aext, cext = ext(video, anchor["key"]), ext(video, candidate["key"])
    touched = {str(key) for key in ns["touched_holds"](rec, video, 4)}
    starts = {str(key) for key in rec.start}
    # Candidate unary information plus explicit anchor-candidate relations.
    candidate_unary = list(candidate["features"])
    relation = [
        dx,
        dy,
        abs(dx),
        abs(dy),
        min(distance, 2.0),
        float(distance <= 0.20),
        float(distance <= 0.30),
        float(distance <= 0.42),
        float(distance <= 0.60),
        float(dy < 0),
        float(acolour is not None and ccolour is not None and iph.same(acolour, ccolour, q)),
        colour_distance(acolour, ccolour),
        abs((acolour[0] if acolour else 0.0) - (ccolour[0] if ccolour else 0.0)) / 100.0,
        abs((acolour[1] if acolour else 0.0) - (ccolour[1] if ccolour else 0.0)) / 100.0,
        float(acolour is not None and ccolour is not None and acolour[1] < 12 and ccolour[1] < 12),
        float(anchor["key"] in starts),
        float(anchor["key"] in touched),
        float(candidate["key"] in starts),
        float(candidate["key"] in touched),
        *[float(value) for value in aext[14:18]],
        *[float(value) for value in cext[14:18]],
        *[float(value) for value in aext[22:26]],
        *[float(value) for value in cext[22:26]],
    ]
    return candidate_unary + relation


pair_rows = {}
for video in videos:
    by_key, _ = row_maps(video)
    anchors = [by_key[str(key)] for key in automatic_anchor_keys(video) if str(key) in by_key]
    rows = []
    for anchor in anchors:
        for candidate in rows_by_video[video]:
            if anchor["index"] == candidate["index"]:
                continue
            rows.append(
                {
                    "video": video,
                    "anchor_index": anchor["index"],
                    "candidate_index": candidate["index"],
                    "label": int(anchor["label"] and candidate["label"]),
                    "features": pair_feature(video, anchor, candidate),
                }
            )
    pair_rows[video] = rows


class PairMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, 64),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, values):
        return self.net(values).squeeze(1)


def pair_matrix(subset):
    rows = [row for video in subset for row in pair_rows[video]]
    return (
        np.asarray([row["features"] for row in rows], np.float32),
        np.asarray([row["label"] for row in rows], np.float32),
        rows,
    )


def fit_pair_model(train):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    x, y, _ = pair_matrix(train)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    z = torch.from_numpy((x - mean) / std)
    target = torch.from_numpy(y)
    model = PairMLP(z.shape[1])
    positive = max(float(target.sum()), 1.0)
    negative = max(float(len(target) - target.sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(negative / positive, 10.0)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
    generator = torch.Generator().manual_seed(SEED)
    best_loss = float("inf")
    best_state = None
    stale = 0
    for _ in range(70):
        permutation = torch.randperm(len(z), generator=generator)
        total = 0.0
        model.train()
        for start in range(0, len(z), 1024):
            idx = permutation[start : start + 1024]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(z[idx]), target[idx])
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(idx)
        epoch_loss = total / len(z)
        if epoch_loss < best_loss - 1e-4:
            best_loss = epoch_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return mean, std, model, best_loss


def node_scores(model_bundle, subset):
    mean, std, model, _ = model_bundle
    x, _, pairs = pair_matrix(subset)
    model.eval()
    with torch.no_grad():
        probability = torch.sigmoid(model(torch.from_numpy((x - mean) / std))).numpy()
    scores = {video: {row["index"]: 0.0 for row in rows_by_video[video]} for video in subset}
    for score, pair in zip(probability, pairs):
        current = scores[pair["video"]][pair["candidate_index"]]
        if score > current:
            scores[pair["video"]][pair["candidate_index"]] = float(score)
    return scores


def selection_from_threshold(subset, scores, threshold):
    return {
        video: {index for index, score in scores[video].items() if score >= threshold}
        for video in subset
    }


def hybrid_topk(subset, scores, k):
    selection = {video: set(fixed["majority_add"][video]) for video in subset}
    for video in subset:
        extras = sorted(
            ((score, index) for index, score in scores[video].items() if index not in selection[video]),
            reverse=True,
        )
        selection[video].update(index for _, index in extras[:k])
    return selection


def metric(selection, subset):
    return ns["selection_metrics"](selection, subset)


def best_threshold(subset, scores):
    values = np.asarray([score for video in subset for score in scores[video].values()])
    thresholds = sorted(set(float(value) for value in np.quantile(values, np.linspace(0.02, 0.98, 120))))
    best = None
    for threshold in thresholds:
        result = metric(selection_from_threshold(subset, scores, threshold), subset)
        value = (result["f1"], result["precision"], result["recall"])
        if best is None or value > best[0]:
            best = (value, threshold)
    return best[1]


def best_k(subset, scores):
    best = None
    for k in range(0, 7):
        result = metric(hybrid_topk(subset, scores, k), subset)
        value = (result["f1"], result["precision"], result["recall"], -k)
        if best is None or value > best[0]:
            best = (value, k)
    return best[1]


groups = sorted({records[video].g for video in videos}, key=lambda value: "null" if value is None else value)
fold_of = {group: index % 5 for index, group in enumerate(groups)}
oof_scores = {video: {} for video in videos}
fold_report = []
for fold in range(5):
    train = [video for video in videos if fold_of[records[video].g] != fold]
    test = [video for video in videos if fold_of[records[video].g] == fold]
    model = fit_pair_model(train)
    train_scores = node_scores(model, train)
    test_scores = node_scores(model, test)
    threshold = best_threshold(train, train_scores)
    topk = best_k(train, train_scores)
    for video in test:
        oof_scores[video] = test_scores[video]
    fold_report.append(
        {
            "fold": fold,
            "train_videos": len(train),
            "test_videos": len(test),
            "pairs": sum(len(pair_rows[video]) for video in train),
            "positive_pairs": sum(row["label"] for video in train for row in pair_rows[video]),
            "threshold": threshold,
            "topk": topk,
            "train_loss": model[3],
            "threshold_test": metric(selection_from_threshold(test, test_scores, threshold), test),
            "hybrid_test": metric(hybrid_topk(test, test_scores, topk), test),
        }
    )
    print(f"fold {fold + 1}/5 threshold={threshold:.3f} topk={topk} loss={model[3]:.4f}", flush=True)


def aggregate_fold_metric(name):
    human = sum(row[name]["human"] for row in fold_report)
    found = sum(row[name]["true_positive"] for row in fold_report)
    selected = sum(row[name]["selected"] for row in fold_report)
    recall = found / human
    precision = found / selected if selected else 0.0
    return {
        "human": human,
        "true_positive": found,
        "selected": selected,
        "recall": recall,
        "precision": precision,
        "f1": 2 * recall * precision / (recall + precision) if recall + precision else 0.0,
        "mean_list": selected / len(videos),
    }


fixed_oof_topk = {
    f"add_top_{k}": metric(hybrid_topk(videos, oof_scores, k), videos)
    for k in (1, 2, 3)
}


def hybrid_threshold(subset, scores, threshold):
    selection = {video: set(fixed["majority_add"][video]) for video in subset}
    for video in subset:
        selection[video].update(
            index for index, score in scores[video].items() if score >= threshold
        )
    return selection


def oof_curve(selection_builder):
    values = np.asarray([score for video in videos for score in oof_scores[video].values()])
    thresholds = sorted(set(float(value) for value in np.quantile(values, np.linspace(0.0, 1.0, 301))))
    points = []
    for threshold in thresholds:
        result = metric(selection_builder(videos, oof_scores, threshold), videos)
        points.append({"threshold": threshold, **result})
    return points


oof_relation_curve = oof_curve(selection_from_threshold)
oof_hybrid_curve = oof_curve(hybrid_threshold)
balanced_reference = json.loads(
    (CACHE / "recovery_balanced_compare.json").read_text(encoding="utf-8")
)["contact"]["metrics"]


def simultaneous_improvements(curve, reference):
    points = [
        row for row in curve
        if row["recall"] > reference["recall"]
        and row["precision"] > reference["precision"]
    ]
    return {
        "count": len(points),
        "best_f1": max(points, key=lambda row: (row["f1"], row["precision"])) if points else None,
    }


oof_curve_summary = {
    "relation_best_f1": max(oof_relation_curve, key=lambda row: (row["f1"], row["precision"])),
    "hybrid_best_f1": max(oof_hybrid_curve, key=lambda row: (row["f1"], row["precision"])),
    "hybrid_beating_majority_add_both": simultaneous_improvements(
        oof_hybrid_curve, ns["fixed_metrics"]["majority_add"]
    ),
    "hybrid_beating_contact_balanced_both": simultaneous_improvements(
        oof_hybrid_curve, balanced_reference
    ),
}


def rule_graph_selection(video, radius):
    rec = records[video]
    refs, _ = ns["majority_ref"](rec, video)
    keys = [key for key in rec.hv if str(key) in rec.idx and str(key) in rec.cen]
    eligible = {
        key for key in keys
        if key in rec.lc and refs and any(iph.same(rec.lc[key], ref, q) for ref in refs)
    }
    edges = {key: [] for key in eligible}
    eligible_list = list(eligible)
    for number, left in enumerate(eligible_list):
        for right in eligible_list[number + 1 :]:
            if math.dist(rec.cen[str(left)], rec.cen[str(right)]) <= radius:
                edges[left].append(right)
                edges[right].append(left)
    seeds = [key for key in automatic_anchor_keys(video) if key in eligible]
    reached = set(seeds)
    queue = deque(seeds)
    while queue:
        left = queue.popleft()
        for right in edges[left]:
            if right not in reached:
                reached.add(right)
                queue.append(right)
    forced = set(automatic_anchor_keys(video))
    chosen_keys = reached | forced
    return {rec.idx[str(key)] for key in chosen_keys if str(key) in rec.idx}


radii = [0.20, 0.25, 0.30, 0.35, 0.42, 0.50, 0.60]
rule_metrics = {}
for radius in radii:
    selection = {video: rule_graph_selection(video, radius) for video in videos}
    rule_metrics[str(radius)] = metric(selection, videos)


rule_cv_selection = {video: set() for video in videos}
rule_choices = []
for fold in range(5):
    train = [video for video in videos if fold_of[records[video].g] != fold]
    test = [video for video in videos if fold_of[records[video].g] == fold]
    candidates = []
    for radius in radii:
        selection = {video: rule_graph_selection(video, radius) for video in train}
        result = metric(selection, train)
        candidates.append(((result["f1"], result["precision"], result["recall"]), radius))
    chosen_radius = max(candidates)[1]
    rule_choices.append(chosen_radius)
    for video in test:
        rule_cv_selection[video] = rule_graph_selection(video, chosen_radius)


def oracle_connectivity(radius, repair_missing_seed=False):
    selection = {}
    for video in videos:
        rec = records[video]
        route_indices = set(rec.clicked)
        by_key, by_index = row_maps(video)
        route_rows = [by_index[index] for index in route_indices if index in by_index]
        if not route_rows:
            selection[video] = set()
            continue
        correct_anchor_indices = {
            by_key[str(key)]["index"]
            for key in automatic_anchor_keys(video)
            if str(key) in by_key and by_key[str(key)]["index"] in route_indices
        }
        if not correct_anchor_indices and repair_missing_seed:
            correct_anchor_indices.add(route_rows[0]["index"])
        edges = {row["index"]: [] for row in route_rows}
        for number, left in enumerate(route_rows):
            lc = rec.cen.get(left["key"])
            if lc is None:
                continue
            for right in route_rows[number + 1 :]:
                rc = rec.cen.get(right["key"])
                if rc is not None and math.dist(lc, rc) <= radius:
                    edges[left["index"]].append(right["index"])
                    edges[right["index"]].append(left["index"])
        reached = set(correct_anchor_indices)
        queue = deque(correct_anchor_indices)
        while queue:
            left = queue.popleft()
            for right in edges.get(left, []):
                if right not in reached:
                    reached.add(right)
                    queue.append(right)
        selection[video] = reached
    return metric(selection, videos)


oracle_connectivity_metrics = {
    str(radius): {
        "observed_correct_anchors": oracle_connectivity(radius, False),
        "one_true_seed_if_needed": oracle_connectivity(radius, True),
    }
    for radius in radii
}


result = {
    "dataset": {
        "videos": len(videos),
        "groups": len(groups),
        "candidate_nodes": sum(len(rows_by_video[video]) for video in videos),
        "pair_rows": sum(len(pair_rows[video]) for video in videos),
        "positive_pair_rows": sum(row["label"] for video in videos for row in pair_rows[video]),
    },
    "reference": {
        "original_baseline": ns["fixed_metrics"]["baseline"],
        "majority_add": ns["fixed_metrics"]["majority_add"],
        "contact_balanced_previous": balanced_reference,
    },
    "existing_start_oracles": ns["oracle_metrics"],
    "oracle_route_connectivity": oracle_connectivity_metrics,
    "rule_graph_all_radii": rule_metrics,
    "rule_graph_5fold": {
        "choices": rule_choices,
        "metrics": metric(rule_cv_selection, videos),
    },
    "pair_mlp_5fold": {
        "folds": fold_report,
        "trained_threshold": aggregate_fold_metric("threshold_test"),
        "trained_hybrid_topk": aggregate_fold_metric("hybrid_test"),
        "fixed_oof_topk": fixed_oof_topk,
        "oof_pr_diagnostic": oof_curve_summary,
        "seed": SEED,
        "architecture": "shared pair MLP 64-32, candidate unary + anchor-candidate relation features",
    },
    "notes": [
        "Quick feasibility only: 5 group folds and one random seed.",
        "Pair labels are positive only when both the automatic anchor and candidate are clicked route holds.",
        "Oracle connectivity uses true route-to-route edges and is an upper-bound diagnostic, not an implementable score.",
    ],
}
OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(OUTPUT)
print(json.dumps({
    "reference": result["reference"],
    "oracle_route_connectivity": oracle_connectivity_metrics,
    "rule_graph_5fold": result["rule_graph_5fold"],
    "pair_mlp_5fold": {
        "trained_threshold": result["pair_mlp_5fold"]["trained_threshold"],
        "trained_hybrid_topk": result["pair_mlp_5fold"]["trained_hybrid_topk"],
        "fixed_oof_topk": fixed_oof_topk,
    },
}, ensure_ascii=False, indent=2))
