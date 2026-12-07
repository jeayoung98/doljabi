from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import runpy
import time

import numpy as np
import torch
from torch import nn


PROJECT = Path(r"C:\S15P31A203")
CACHE = PROJECT / ".venv"
OUTPUT = CACHE / "recovery_start_graph_clean.json"
SEED = 41
RELATIONS = (
    "hold_spatial",
    "hold_same_colour",
    "start_to_hold",
    "hold_to_start",
    "volume_to_member",
    "member_to_volume",
)

torch.set_num_threads(min(torch.get_num_threads(), 16))
np.random.seed(SEED)
torch.manual_seed(SEED)

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(CACHE / "recovery_rank_experiment.py"))

records = ns["records"]
videos = ns["videos"]
iph = ns["iph"]
colour_rule = ns["q"]


def unique(values):
    return list(dict.fromkeys(values))


def colour_values(colour):
    if colour is None:
        return [0.0] * 6
    light, chroma, hue = [float(value) for value in colour]
    angle = math.radians(hue)
    return [1.0, light / 100.0, chroma / 100.0, math.sin(angle), math.cos(angle), float(chroma < 12)]


def add_edge(edges, relation, source, target, weight=1.0):
    edges[relation][0].append(int(source))
    edges[relation][1].append(int(target))
    edges[relation][2].append(float(max(weight, 1e-4)))


def build_graph(video):
    rec = records[video]
    valid = [key for key in rec.hv if str(key) in rec.idx and str(key) in rec.cen]
    key_by_string = {str(key): key for key in valid}
    start_keys = [key_by_string[str(key)] for key in unique(rec.start) if str(key) in key_by_string]
    start_centers = [rec.cen[str(key)] for key in start_keys]
    start_x = float(np.mean([value[0] for value in start_centers])) if start_centers else 0.5
    start_y = float(np.mean([value[1] for value in start_centers])) if start_centers else 0.5
    start_colours = [rec.lc[key] for key in start_keys if key in rec.lc]
    volume_members = set().union(*rec.vol.values()) if rec.vol else set()

    nodes, labels, hold_mask, hold_indices = [], [], [], []
    key_to_node = {}
    edges = {name: [[], [], []] for name in RELATIONS}

    for key in valid:
        string_key = str(key)
        geometry = rec.hv[key]
        center = rec.cen[string_key]
        colour = rec.lc.get(key)
        width = float(geometry[2]) if len(geometry) > 2 else 0.0
        height = float(geometry[3]) if len(geometry) > 3 else 0.0
        confidence = float(geometry[4]) if len(geometry) > 4 else 0.0
        meta = rec.hold_meta.get(string_key, {})
        bundle_confidence = float(meta.get("confidence") or 0.0)
        dx, dy = center[0] - start_x, center[1] - start_y
        distance = math.hypot(dx, dy)
        same_start = float(
            colour is not None
            and start_colours
            and any(iph.same(colour, reference, colour_rule) for reference in start_colours)
        )
        colour_distance = ns["colour_distance"](colour, start_colours)
        local_same = 0
        if colour is not None:
            for other in valid:
                if other == key or other not in rec.lc:
                    continue
                if math.dist(center, rec.cen[str(other)]) <= 0.35 and iph.same(colour, rec.lc[other], colour_rule):
                    local_same += 1
        base = [
            *colour_values(colour),
            float(center[0]),
            float(center[1]),
            float(dx),
            float(dy),
            float(distance),
            same_start,
            float(colour_distance),
            min(local_same, 20) / 20.0,
            width,
            height,
            width * height,
            confidence,
            bundle_confidence,
            float(key in start_keys),
            float(key in rec.vol or key in volume_members),
            float(len(start_keys) == 1),
        ]
        key_to_node[key] = len(nodes)
        nodes.append(base + [1.0, 0.0, 0.0, 0.0])
        labels.append(float(rec.idx[string_key] in rec.clicked))
        hold_mask.append(True)
        hold_indices.append(int(rec.idx[string_key]))

    # Start-time hand nodes only. No move/top contacts are read or encoded.
    hand_nodes = []
    for hand_number in range(2):
        hand_nodes.append(len(nodes))
        nodes.append([0.0] * 22 + [0.0, 1.0, float(hand_number == 0), float(hand_number == 1)])
        labels.append(0.0)
        hold_mask.append(False)
    for hand_number, raw_key in enumerate(rec.start[:2]):
        key = key_by_string.get(str(raw_key))
        if key is None:
            continue
        hold_node = key_to_node[key]
        add_edge(edges, "start_to_hold", hand_nodes[hand_number], hold_node)
        add_edge(edges, "hold_to_start", hold_node, hand_nodes[hand_number])

    for left in valid:
        left_center = rec.cen[str(left)]
        spatial, same_colour = [], []
        for right in valid:
            if right == left:
                continue
            distance = math.dist(left_center, rec.cen[str(right)])
            if distance <= 0.60:
                spatial.append((distance, right))
            if (
                distance <= 0.90
                and left in rec.lc
                and right in rec.lc
                and iph.same(rec.lc[left], rec.lc[right], colour_rule)
            ):
                same_colour.append((distance, right))
        for distance, right in sorted(spatial)[:6]:
            add_edge(edges, "hold_spatial", key_to_node[left], key_to_node[right], math.exp(-distance / 0.30))
        for distance, right in sorted(same_colour)[:8]:
            add_edge(edges, "hold_same_colour", key_to_node[left], key_to_node[right], math.exp(-distance / 0.55))

    for raw_volume, raw_members in rec.vol.items():
        volume = key_by_string.get(str(raw_volume))
        if volume is None:
            continue
        for raw_member in raw_members:
            member = key_by_string.get(str(raw_member))
            if member is None or member == volume:
                continue
            add_edge(edges, "volume_to_member", key_to_node[volume], key_to_node[member])
            add_edge(edges, "member_to_volume", key_to_node[member], key_to_node[volume])

    return {
        "x": np.asarray(nodes, np.float32),
        "y": np.asarray(labels, np.float32),
        "hold_mask": np.asarray(hold_mask, bool),
        "hold_indices": hold_indices,
        "edges": edges,
    }


print("building start-only graphs", flush=True)
graphs = {video: build_graph(video) for video in videos}


def combine(subset, relations):
    xs, ys, masks, refs = [], [], [], []
    edge_data = {name: [[], [], []] for name in relations}
    offset = 0
    for video in subset:
        graph = graphs[video]
        xs.append(graph["x"])
        ys.append(graph["y"])
        masks.append(graph["hold_mask"])
        refs.extend((video, index) for index in graph["hold_indices"])
        for name in relations:
            source, target, weight = graph["edges"][name]
            edge_data[name][0].extend(value + offset for value in source)
            edge_data[name][1].extend(value + offset for value in target)
            edge_data[name][2].extend(weight)
        offset += len(graph["x"])
    edges = {
        name: (
            torch.tensor(value[0], dtype=torch.long),
            torch.tensor(value[1], dtype=torch.long),
            torch.tensor(value[2], dtype=torch.float32),
        )
        for name, value in edge_data.items()
    }
    return {
        "x": torch.from_numpy(np.concatenate(xs)),
        "y": torch.from_numpy(np.concatenate(ys)),
        "mask": torch.from_numpy(np.concatenate(masks)),
        "refs": refs,
        "edges": edges,
    }


class RelationLayer(nn.Module):
    def __init__(self, width, relations):
        super().__init__()
        self.self_linear = nn.Linear(width, width)
        self.relation_linears = nn.ModuleDict({name: nn.Linear(width, width, bias=False) for name in relations})
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden, edges):
        output = self.self_linear(hidden)
        for name, (source, target, weight) in edges.items():
            if len(source) == 0:
                continue
            messages = self.relation_linears[name](hidden[source]) * weight[:, None]
            aggregate = torch.zeros_like(hidden)
            aggregate.index_add_(0, target, messages)
            denominator = torch.zeros(len(hidden), dtype=hidden.dtype)
            denominator.index_add_(0, target, weight)
            output = output + aggregate / denominator.clamp_min(1.0)[:, None]
        return torch.nn.functional.gelu(self.norm(output))


class Model(nn.Module):
    def __init__(self, input_width, relations, hidden=32):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(input_width, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.layers = nn.ModuleList([RelationLayer(hidden, relations) for _ in range(2)])
        self.output = nn.Linear(hidden, 1)

    def forward(self, values, edges):
        hidden = self.input(values)
        for layer in self.layers:
            hidden = hidden + 0.88 * layer(hidden, edges)
        return self.output(hidden).squeeze(-1)


def fit(train_videos, relations):
    torch.manual_seed(SEED)
    batch = combine(train_videos, relations)
    mean = batch["x"].mean(0)
    std = batch["x"].std(0)
    std[std < 1e-5] = 1.0
    values = (batch["x"] - mean) / std
    target = batch["y"][batch["mask"]]
    model = Model(values.shape[1], relations)
    positives = max(float(target.sum()), 1.0)
    negatives = max(float(len(target) - target.sum()), 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(negatives / positives, 10.0)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    best_loss, best_state, stale = float("inf"), None, 0
    for _ in range(55):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(values, batch["edges"])[batch["mask"]], target)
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
    model.load_state_dict(best_state)
    return mean, std, model, best_loss


def predict(bundle, subset, relations):
    mean, std, model, _ = bundle
    batch = combine(subset, relations)
    model.eval()
    with torch.no_grad():
        values = torch.sigmoid(model((batch["x"] - mean) / std, batch["edges"]))[batch["mask"]]
    scores = {video: {} for video in subset}
    for (video, index), score in zip(batch["refs"], values.tolist()):
        scores[video][index] = float(score)
    return scores


def select_topn(subset, scores, count):
    return {
        video: {index for _, index in sorted(((score, index) for index, score in scores[video].items()), reverse=True)[:count]}
        for video in subset
    }


def metric(selection, subset):
    return ns["selection_metrics"](selection, subset)


def choose_count(subset, scores, recall_floor):
    feasible, fallback = [], []
    for count in range(6, 26):
        result = metric(select_topn(subset, scores, count), subset)
        fallback.append(((result["f1"], result["recall"], result["precision"], -count), count))
        if result["recall"] >= recall_floor:
            feasible.append(((result["precision"], result["f1"], -count), count))
    return max(feasible)[1] if feasible else max(fallback)[1]


def aggregate(rows):
    human = sum(row["metric"]["human"] for row in rows)
    found = sum(row["metric"]["true_positive"] for row in rows)
    selected = sum(row["metric"]["selected"] for row in rows)
    recall, precision = found / human, found / selected
    return {
        "human": human,
        "true_positive": found,
        "selected": selected,
        "recall": recall,
        "precision": precision,
        "f1": 2 * recall * precision / (recall + precision),
        "mean_list": selected / len(videos),
    }


if __name__ == "__main__":
    groups = sorted({records[video].g for video in videos}, key=lambda value: "null" if value is None else value)
    outer_fold = {group: index % 5 for index, group in enumerate(groups)}
    reference = ns["fixed_metrics"]["baseline"]
    configs = {"unary": (), "static_relation_graph": RELATIONS}
    experiments = {}
    started = time.time()

    for config_name, relations in configs.items():
        print(f"training {config_name}", flush=True)
        rows = []
        for fold in range(5):
            train = [video for video in videos if outer_fold[records[video].g] != fold]
            test = [video for video in videos if outer_fold[records[video].g] == fold]
            inner_groups = sorted({records[video].g for video in train}, key=lambda value: "null" if value is None else value)
            inner_fold = {group: index % 3 for index, group in enumerate(inner_groups)}
            inner_scores = {video: {} for video in train}
            for inner in range(3):
                inner_train = [video for video in train if inner_fold[records[video].g] != inner]
                inner_test = [video for video in train if inner_fold[records[video].g] == inner]
                inner_model = fit(inner_train, relations)
                predicted = predict(inner_model, inner_test, relations)
                for video in inner_test:
                    inner_scores[video] = predicted[video]
            count = choose_count(train, inner_scores, reference["recall"])
            outer_model = fit(train, relations)
            test_scores = predict(outer_model, test, relations)
            result = metric(select_topn(test, test_scores, count), test)
            rows.append({"fold": fold, "count": count, "test_videos": len(test), "metric": result})
            print(f"{config_name} fold {fold + 1}/5 count={count} R={result['recall']:.3f} P={result['precision']:.3f}", flush=True)
        experiments[config_name] = {"relations": list(relations), "folds": rows, "nested_metric": aggregate(rows)}

    result = {
        "task": "route holds from start-time information only",
        "dataset": {"videos": len(videos), "groups": len(groups), "hold_nodes": sum(int(graph["hold_mask"].sum()) for graph in graphs.values())},
        "reference": reference,
        "experiments": experiments,
        "runtime_seconds": time.time() - started,
        "seed": SEED,
        "feature_audit": {
            "allowed": ["hold LCh colour", "hold center/size/confidence", "start-hold identity", "start-relative geometry", "volume membership", "static hold relations"],
            "excluded": ["all move/top contacts", "first-four touches", "touch order", "distance to future touched holds", "contact quality/support", "tape features extracted across the climb"],
        },
        "notes": [
            "Nested outer-5/inner-3 group validation with one seed.",
            "No contacts.parquet or moves.csv values are used as model features.",
            "Tape is intentionally excluded until it can be extracted from a pre-climb/start frame only.",
        ],
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUTPUT, flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
