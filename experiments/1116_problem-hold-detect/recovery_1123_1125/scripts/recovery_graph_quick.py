from __future__ import annotations

from collections import defaultdict
import contextlib
import io
import json
import math
from pathlib import Path
import runpy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn


PROJECT = Path(r"C:\S15P31A203")
CACHE = PROJECT / ".venv"
OUTPUT = CACHE / "recovery_graph_quick.json"
SEED = 29
LIMBS = ("LH", "RH", "LF", "RF")
RELATIONS = (
    "hold_spatial",
    "hold_same_colour",
    "limb_to_hold",
    "hold_to_limb",
    "tape_to_hold",
    "hold_to_tape",
    "start_tape_to_tape",
    "tape_to_start_tape",
)

torch.set_num_threads(min(torch.get_num_threads(), 16))
np.random.seed(SEED)
torch.manual_seed(SEED)

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(CACHE / "recovery_rank_experiment.py"))

records = ns["records"]
videos = ns["videos"]
rows_by_video = ns["rows_by_video"]
fixed = ns["fixed"]
iph = ns["iph"]
colour_rule = ns["q"]
out_dir = ns["OUT_DIR"]
extended_bundle = json.loads((CACHE / "recovery_extended_features.json").read_text(encoding="utf-8"))
extended = extended_bundle["per_video"]
extended_names = extended_bundle["feature_names"]
balanced_reference = json.loads(
    (CACHE / "recovery_balanced_compare.json").read_text(encoding="utf-8")
)["contact"]["metrics"]


def ext_values(video: str, key: str) -> list[float]:
    return [float(value) for value in extended.get(video, {}).get(str(key), [0.0] * len(extended_names))]


def add_edge(edges, relation, source, target, weight=1.0):
    edges[relation][0].append(int(source))
    edges[relation][1].append(int(target))
    edges[relation][2].append(float(max(weight, 1e-4)))


def contact_relations(video: str, key_to_node: dict[str, int], limb_nodes: dict[str, int]):
    path = out_dir / video / "experiments/contacts/contacts.parquet"
    if not path.exists():
        return []
    frame = pd.read_parquet(path)
    if len(frame) == 0:
        return []
    segments = ns["segments_of"](video)
    if len(segments):
        values = frame.frame_idx.to_numpy()[:, None]
        frame = frame[((values >= segments[:, 0]) & (values <= segments[:, 1])).any(axis=1)].copy()
    frame = frame[frame.limb.isin(LIMBS)].copy()
    if len(frame) == 0:
        return []
    inferred = frame.inferred_hold.notna()
    frame["target"] = frame.hold_id.astype(str)
    frame.loc[inferred, "target"] = frame.loc[inferred, "inferred_hold"].astype(str)
    frame = frame[frame.target.isin(key_to_node)].copy()
    if len(frame) == 0:
        return []
    frame["was_inferred"] = inferred.loc[frame.index].astype(float)
    frame["quality"] = (
        frame.max_visibility.fillna(0).clip(0, 1)
        * np.exp(-4.0 * frame.gap_stature.fillna(0.25).clip(0, 1))
        / (1.0 + 0.25 * frame.speed_stature_s.fillna(2.0).clip(0, 8))
    )
    maximum = frame.groupby("limb").size().to_dict()
    rows = []
    for (limb, target), group in frame.groupby(["limb", "target"]):
        support = len(group) / max(maximum.get(limb, len(group)), 1)
        quality = float(group.quality.median())
        direct = 1.0 - float(group.was_inferred.mean())
        weight = 0.45 * support + 0.45 * quality + 0.10 * direct
        rows.append((limb_nodes[str(limb)], key_to_node[str(target)], weight))
    return rows


def node_vector(base, node_type, limb=None, center=(0.0, 0.0), tape=None):
    type_features = [float(node_type == name) for name in ("hold", "limb", "tape", "start_tape")]
    limb_features = [float(limb == name) for name in LIMBS]
    tape = tape or [0.0, 0.0, 0.0, 0.0]
    auxiliary = [float(center[0]), float(center[1]), *[float(value) for value in tape]]
    return [*base, *type_features, *limb_features, *auxiliary]


def build_graph(video: str):
    rec = records[video]
    hold_rows = rows_by_video[video]
    base_width = len(hold_rows[0]["features"]) + len(extended_names)
    nodes = []
    labels = []
    hold_mask = []
    hold_indices = []
    key_to_node = {}
    edges = {name: [[], [], []] for name in RELATIONS}

    for row in hold_rows:
        key = str(row["key"])
        center = rec.cen.get(key, (0.0, 0.0))
        base = [float(value) for value in row["features"]] + ext_values(video, key)
        key_to_node[key] = len(nodes)
        nodes.append(node_vector(base, "hold", center=center))
        labels.append(float(row["label"]))
        hold_mask.append(True)
        hold_indices.append(int(row["index"]))

    limb_nodes = {}
    for limb in LIMBS:
        limb_nodes[limb] = len(nodes)
        nodes.append(node_vector([0.0] * base_width, "limb", limb=limb))
        labels.append(0.0)
        hold_mask.append(False)

    start_tape_node = len(nodes)
    nodes.append(node_vector([0.0] * base_width, "start_tape"))
    labels.append(0.0)
    hold_mask.append(False)

    tape_count = 0
    for row in hold_rows:
        key = str(row["key"])
        values = ext_values(video, key)
        tape = values[22:26]
        if tape[0] <= 0:
            continue
        tape_node = len(nodes)
        center = rec.cen.get(key, (0.0, 0.0))
        tape_base = [0.0] * base_width
        tape_base[len(row["features"]) + 22 : len(row["features"]) + 26] = tape
        nodes.append(node_vector(tape_base, "tape", center=center, tape=tape))
        labels.append(0.0)
        hold_mask.append(False)
        hold_node = key_to_node[key]
        attach = min(max(tape[0], 0.0), 1.0)
        match = min(max(tape[3], 0.0), 1.0)
        add_edge(edges, "tape_to_hold", tape_node, hold_node, attach)
        add_edge(edges, "hold_to_tape", hold_node, tape_node, attach)
        add_edge(edges, "start_tape_to_tape", start_tape_node, tape_node, 0.02 + match)
        add_edge(edges, "tape_to_start_tape", tape_node, start_tape_node, 0.02 + match)
        tape_count += 1

    keys = list(key_to_node)
    for left_key in keys:
        left_center = rec.cen.get(left_key)
        if left_center is None:
            continue
        neighbours = []
        colour_neighbours = []
        left_colour = rec.lc.get(left_key)
        for right_key in keys:
            if right_key == left_key:
                continue
            right_center = rec.cen.get(right_key)
            if right_center is None:
                continue
            distance = math.dist(left_center, right_center)
            if distance <= 0.60:
                neighbours.append((distance, right_key))
            right_colour = rec.lc.get(right_key)
            if (
                left_colour is not None
                and right_colour is not None
                and distance <= 0.90
                and iph.same(left_colour, right_colour, colour_rule)
            ):
                colour_neighbours.append((distance, right_key))
        for distance, right_key in sorted(neighbours)[:6]:
            add_edge(
                edges,
                "hold_spatial",
                key_to_node[left_key],
                key_to_node[right_key],
                math.exp(-distance / 0.30),
            )
        for distance, right_key in sorted(colour_neighbours)[:8]:
            add_edge(
                edges,
                "hold_same_colour",
                key_to_node[left_key],
                key_to_node[right_key],
                math.exp(-distance / 0.55),
            )

    contact_rows = contact_relations(video, key_to_node, limb_nodes)
    for limb_node, hold_node, weight in contact_rows:
        add_edge(edges, "limb_to_hold", limb_node, hold_node, weight)
        add_edge(edges, "hold_to_limb", hold_node, limb_node, weight)

    return {
        "video": video,
        "x": np.asarray(nodes, np.float32),
        "y": np.asarray(labels, np.float32),
        "hold_mask": np.asarray(hold_mask, bool),
        "hold_indices": hold_indices,
        "edges": edges,
        "counts": {
            "holds": len(hold_rows),
            "limbs": len(LIMBS),
            "tapes": tape_count,
            "contact_edges": len(contact_rows),
        },
    }


print("building heterogeneous graphs", flush=True)
graphs = {}
for number, video in enumerate(videos, 1):
    graphs[video] = build_graph(video)
    if number % 10 == 0 or number == len(videos):
        print(f"graph {number}/{len(videos)}", flush=True)


def combine(subset, enabled_relations):
    xs, ys, masks, refs = [], [], [], []
    sources = {name: [] for name in enabled_relations}
    targets = {name: [] for name in enabled_relations}
    weights = {name: [] for name in enabled_relations}
    offset = 0
    for video in subset:
        graph = graphs[video]
        xs.append(graph["x"])
        ys.append(graph["y"])
        masks.append(graph["hold_mask"])
        refs.extend((video, index) for index in graph["hold_indices"])
        for name in enabled_relations:
            source, target, weight = graph["edges"][name]
            sources[name].extend(value + offset for value in source)
            targets[name].extend(value + offset for value in target)
            weights[name].extend(weight)
        offset += len(graph["x"])
    relation_tensors = {}
    for name in enabled_relations:
        relation_tensors[name] = (
            torch.tensor(sources[name], dtype=torch.long),
            torch.tensor(targets[name], dtype=torch.long),
            torch.tensor(weights[name], dtype=torch.float32),
        )
    return {
        "x": torch.from_numpy(np.concatenate(xs)),
        "y": torch.from_numpy(np.concatenate(ys)),
        "hold_mask": torch.from_numpy(np.concatenate(masks)),
        "refs": refs,
        "edges": relation_tensors,
    }


class RelationLayer(nn.Module):
    def __init__(self, width, relations):
        super().__init__()
        self.self_linear = nn.Linear(width, width)
        self.relation_linears = nn.ModuleDict({name: nn.Linear(width, width, bias=False) for name in relations})
        self.normalization = nn.LayerNorm(width)

    def forward(self, hidden, edges):
        output = self.self_linear(hidden)
        for name, (source, target, weight) in edges.items():
            if len(source) == 0:
                continue
            message = self.relation_linears[name](hidden[source]) * weight[:, None]
            aggregate = torch.zeros_like(hidden)
            aggregate.index_add_(0, target, message)
            denominator = torch.zeros(len(hidden), dtype=hidden.dtype)
            denominator.index_add_(0, target, weight)
            output = output + aggregate / denominator.clamp_min(1.0)[:, None]
        return torch.nn.functional.gelu(self.normalization(output))


class TinyHeteroGNN(nn.Module):
    def __init__(self, input_width, relations, hidden=40):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(input_width, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.layers = nn.ModuleList([RelationLayer(hidden, relations) for _ in range(2)])
        self.dropout = nn.Dropout(0.12)
        self.output = nn.Linear(hidden, 1)

    def forward(self, values, edges):
        hidden = self.input(values)
        for layer in self.layers:
            hidden = hidden + self.dropout(layer(hidden, edges))
        return self.output(hidden).squeeze(-1)


def fit_model(train_videos, relations):
    torch.manual_seed(SEED)
    batch = combine(train_videos, relations)
    mean = batch["x"].mean(dim=0)
    std = batch["x"].std(dim=0)
    std[std < 1e-5] = 1.0
    values = (batch["x"] - mean) / std
    mask = batch["hold_mask"]
    target = batch["y"][mask]
    model = TinyHeteroGNN(values.shape[1], relations)
    positive = max(float(target.sum()), 1.0)
    negative = max(float(len(target) - target.sum()), 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(negative / positive, 10.0)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    best_loss = float("inf")
    best_state = None
    stale = 0
    for _ in range(55):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(values, batch["edges"])[mask], target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        optimizer.step()
        current = loss.detach().item()
        if current < best_loss - 2e-4:
            best_loss = current
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return mean, std, model, best_loss


def predict(bundle, subset, relations):
    mean, std, model, _ = bundle
    batch = combine(subset, relations)
    model.eval()
    with torch.no_grad():
        probability = torch.sigmoid(model((batch["x"] - mean) / std, batch["edges"]))[batch["hold_mask"]]
    scores = {video: {} for video in subset}
    for (video, index), score in zip(batch["refs"], probability.tolist()):
        scores[video][index] = float(score)
    return scores


def metric(selection, subset):
    return ns["selection_metrics"](selection, subset)


def threshold_selection(subset, scores, threshold):
    return {
        video: {index for index, score in scores[video].items() if score >= threshold}
        for video in subset
    }


def hybrid_topk(subset, scores, topk):
    selection = {video: set(fixed["majority_add"][video]) for video in subset}
    for video in subset:
        extra = sorted(
            ((score, index) for index, score in scores[video].items() if index not in selection[video]),
            reverse=True,
        )
        selection[video].update(index for _, index in extra[:topk])
    return selection


def rank_topn(subset, scores, count):
    selection = {}
    for video in subset:
        ranked = sorted(
            ((score, index) for index, score in scores[video].items()),
            reverse=True,
        )
        selection[video] = {index for _, index in ranked[:count]}
    return selection


def best_threshold(subset, scores):
    values = np.asarray([score for video in subset for score in scores[video].values()])
    thresholds = sorted(set(float(value) for value in np.quantile(values, np.linspace(0.02, 0.995, 140))))
    scored = []
    for threshold in thresholds:
        result = metric(threshold_selection(subset, scores, threshold), subset)
        scored.append(((result["f1"], result["precision"], result["recall"]), threshold))
    return max(scored)[1]


def best_threshold_with_recall_floor(subset, scores, recall_floor):
    values = np.asarray([score for video in subset for score in scores[video].values()])
    thresholds = sorted(set(float(value) for value in np.quantile(values, np.linspace(0.005, 0.995, 180))))
    feasible = []
    fallback = []
    for threshold in thresholds:
        result = metric(threshold_selection(subset, scores, threshold), subset)
        fallback.append(((result["recall"], result["precision"], result["f1"]), threshold))
        if result["recall"] >= recall_floor:
            feasible.append(((result["precision"], result["f1"], result["recall"]), threshold))
    return max(feasible)[1] if feasible else max(fallback)[1]


def best_topk(subset, scores):
    scored = []
    for topk in range(0, 7):
        result = metric(hybrid_topk(subset, scores, topk), subset)
        scored.append(((result["f1"], result["precision"], result["recall"], -topk), topk))
    return max(scored)[1]


def best_rank_count(subset, scores, recall_floor):
    feasible = []
    fallback = []
    for count in range(6, 21):
        result = metric(rank_topn(subset, scores, count), subset)
        fallback.append(((result["f1"], result["recall"], result["precision"], -count), count))
        if result["recall"] >= recall_floor:
            feasible.append(((result["precision"], result["f1"], result["recall"], -count), count))
    return max(feasible)[1] if feasible else max(fallback)[1]


def nested_rank_count(outer_train, relations):
    inner_groups = sorted(
        {records[video].g for video in outer_train},
        key=lambda value: "null" if value is None else value,
    )
    inner_fold = {group: index % 3 for index, group in enumerate(inner_groups)}
    inner_oof = {video: {} for video in outer_train}
    for fold in range(3):
        inner_train = [video for video in outer_train if inner_fold[records[video].g] != fold]
        inner_test = [video for video in outer_train if inner_fold[records[video].g] == fold]
        model = fit_model(inner_train, relations)
        scores = predict(model, inner_test, relations)
        for video in inner_test:
            inner_oof[video] = scores[video]
    return best_rank_count(outer_train, inner_oof, balanced_reference["recall"])


def aggregate(folds, key):
    human = sum(row[key]["human"] for row in folds)
    found = sum(row[key]["true_positive"] for row in folds)
    selected = sum(row[key]["selected"] for row in folds)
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


groups = sorted({records[video].g for video in videos}, key=lambda value: "null" if value is None else value)
fold_of = {group: index % 5 for index, group in enumerate(groups)}
configurations = {
    "hold_graph": ("hold_spatial", "hold_same_colour"),
    "full_heterogeneous_graph": RELATIONS,
}
experiments = {}
started = time.time()

for config_name, relations in configurations.items():
    print(f"training {config_name}", flush=True)
    fold_rows = []
    oof_scores = {video: {} for video in videos}
    for fold in range(5):
        train = [video for video in videos if fold_of[records[video].g] != fold]
        test = [video for video in videos if fold_of[records[video].g] == fold]
        model = fit_model(train, relations)
        train_scores = predict(model, train, relations)
        test_scores = predict(model, test, relations)
        threshold = best_threshold(train, train_scores)
        balanced_threshold = best_threshold_with_recall_floor(
            train, train_scores, balanced_reference["recall"]
        )
        topk = best_topk(train, train_scores)
        rank_count = best_rank_count(train, train_scores, balanced_reference["recall"])
        nested_count = None
        if config_name == "full_heterogeneous_graph":
            nested_count = nested_rank_count(train, relations)
        for video in test:
            oof_scores[video] = test_scores[video]
        fold_rows.append({
            "fold": fold,
            "train_videos": len(train),
            "test_videos": len(test),
            "threshold": threshold,
            "balanced_threshold": balanced_threshold,
            "topk": topk,
            "rank_count": rank_count,
            "nested_rank_count": nested_count,
            "train_loss": model[3],
            "threshold_test": metric(threshold_selection(test, test_scores, threshold), test),
            "balanced_test": metric(
                threshold_selection(test, test_scores, balanced_threshold), test
            ),
            "rank_count_test": metric(rank_topn(test, test_scores, rank_count), test),
            "nested_rank_count_test": (
                metric(rank_topn(test, test_scores, nested_count), test)
                if nested_count is not None else None
            ),
            "hybrid_test": metric(hybrid_topk(test, test_scores, topk), test),
        })
        print(
            f"{config_name} fold {fold + 1}/5 threshold={threshold:.3f} balanced={balanced_threshold:.3f} count={rank_count} nested={nested_count} topk={topk} loss={model[3]:.4f}",
            flush=True,
        )

    values = np.asarray([score for video in videos for score in oof_scores[video].values()])
    curve = []
    for threshold in sorted(set(float(value) for value in np.quantile(values, np.linspace(0, 1, 301)))):
        row = metric(threshold_selection(videos, oof_scores, threshold), videos)
        curve.append({"threshold": threshold, **row})
    best_curve = max(curve, key=lambda row: (row["f1"], row["precision"]))
    simultaneous = [
        row for row in curve
        if row["recall"] > balanced_reference["recall"]
        and row["precision"] > balanced_reference["precision"]
    ]
    fixed_topk = {
        f"add_top_{topk}": metric(hybrid_topk(videos, oof_scores, topk), videos)
        for topk in (1, 2, 3)
    }
    fixed_rank_counts = {
        f"top_{count}_per_video": metric(rank_topn(videos, oof_scores, count), videos)
        for count in range(11, 16)
    }
    experiments[config_name] = {
        "relations": list(relations),
        "folds": fold_rows,
        "trained_threshold": aggregate(fold_rows, "threshold_test"),
        "trained_recall_floor_threshold": aggregate(fold_rows, "balanced_test"),
        "trained_rank_count": aggregate(fold_rows, "rank_count_test"),
        "nested_rank_count": (
            aggregate(fold_rows, "nested_rank_count_test")
            if config_name == "full_heterogeneous_graph" else None
        ),
        "trained_hybrid_topk": aggregate(fold_rows, "hybrid_test"),
        "fixed_oof_topk": fixed_topk,
        "fixed_oof_rank_counts": fixed_rank_counts,
        "oof_pr_diagnostic": {
            "best_f1": best_curve,
            "points_beating_contact_balanced_both": len(simultaneous),
            "best_beating_contact_balanced_both": max(simultaneous, key=lambda row: row["f1"]) if simultaneous else None,
        },
    }

edge_counts = {
    relation: sum(len(graph["edges"][relation][0]) for graph in graphs.values())
    for relation in RELATIONS
}
result = {
    "dataset": {
        "videos": len(videos),
        "groups": len(groups),
        "hold_nodes": sum(graph["counts"]["holds"] for graph in graphs.values()),
        "limb_nodes": sum(graph["counts"]["limbs"] for graph in graphs.values()),
        "tape_proxy_nodes": sum(graph["counts"]["tapes"] for graph in graphs.values()),
        "contact_pairs": sum(graph["counts"]["contact_edges"] for graph in graphs.values()),
        "edge_counts": edge_counts,
    },
    "reference": {
        "majority_add": ns["fixed_metrics"]["majority_add"],
        "contact_balanced_previous": balanced_reference,
    },
    "experiments": experiments,
    "runtime_seconds": time.time() - started,
    "seed": SEED,
    "notes": [
        "Quick feasibility experiment: five group folds and one seed.",
        "All candidate holds in a video are processed jointly by a two-layer relation-aware message-passing network.",
        "Limb nodes use LH/RH/LF/RF contact rows from contacts.parquet.",
        "Tape nodes are proxies reconstructed from saved per-hold tape aggregates, not raw tape detections.",
        "OOF PR best points are post-hoc diagnostics; trained-fold thresholds are the fair quick estimate.",
    ],
}
OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(OUTPUT, flush=True)
print(json.dumps({
    "dataset": result["dataset"],
    "reference": result["reference"],
    "experiments": {
        name: {
            "trained_threshold": value["trained_threshold"],
            "trained_recall_floor_threshold": value["trained_recall_floor_threshold"],
            "trained_rank_count": value["trained_rank_count"],
            "nested_rank_count": value["nested_rank_count"],
            "trained_hybrid_topk": value["trained_hybrid_topk"],
            "fixed_oof_topk": value["fixed_oof_topk"],
            "fixed_oof_rank_counts": value["fixed_oof_rank_counts"],
            "oof_pr_diagnostic": value["oof_pr_diagnostic"],
        }
        for name, value in experiments.items()
    },
    "runtime_seconds": result["runtime_seconds"],
}, ensure_ascii=False, indent=2), flush=True)
