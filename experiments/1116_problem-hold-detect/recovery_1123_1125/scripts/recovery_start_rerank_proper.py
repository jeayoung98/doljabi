from __future__ import annotations

import contextlib
import io
import json
import runpy
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT = Path(r"C:\S15P31A203")
CACHE = PROJECT / ".venv"
OUTPUT = CACHE / "recovery_start_rerank_proper.json"
SEEDS = (11, 23, 41, 67, 89)


with contextlib.redirect_stdout(io.StringIO()):
    clean = runpy.run_path(str(CACHE / "recovery_start_graph_clean.py"))

rank = clean["ns"]
records = clean["records"]
videos = clean["videos"]
graphs = clean["graphs"]
fit = clean["fit"]
predict = clean["predict"]
metric = clean["metric"]
fixed = rank["fixed"]

RELATION_SETS = {
    "unary": (),
    "spatial_only": ("hold_spatial",),
    "same_colour_only": ("hold_same_colour",),
    "volume_only": ("volume_to_member", "member_to_volume"),
    "full_static_graph": clean["RELATIONS"],
}


def start_indices(video):
    rec = records[video]
    return {
        rec.idx[str(key)]
        for key in dict.fromkeys(rec.start)
        if str(key) in rec.idx
    }


START = {video: start_indices(video) for video in videos}


def apply_policy(subset, scores, remove_n, add_n):
    """Rerank without replacing the team baseline candidate set.

    `remove_n` drops only the lowest-scoring non-start baseline candidates.
    `add_n` adds only the highest-scoring candidates that were outside the
    original baseline. A pruned baseline hold cannot sneak back through add.
    """
    selection = {}
    for video in subset:
        original = set(fixed["baseline"][video])
        chosen = set(original)
        removable = original - START[video]
        ordered_remove = sorted(
            removable,
            key=lambda index: (scores[video].get(index, -1.0), index),
        )
        chosen.difference_update(ordered_remove[:remove_n])
        outside = set(scores[video]) - original
        ordered_add = sorted(
            outside,
            key=lambda index: (scores[video].get(index, -1.0), index),
            reverse=True,
        )
        chosen.update(ordered_add[:add_n])
        chosen.update(START[video])
        selection[video] = chosen
    return selection


GRID = tuple((remove_n, add_n) for remove_n in range(0, 7) for add_n in range(0, 5))


def tune_policy(subset, scores, mode):
    baseline_metric = metric(fixed["baseline"], subset)
    candidates = []
    for remove_n, add_n in GRID:
        selection = apply_policy(subset, scores, remove_n, add_n)
        result = metric(selection, subset)
        if mode == "strict_joint":
            # Baseline itself (0, 0) is always feasible. The inner folds must
            # show no loss in either metric before the policy can be selected.
            if result["recall"] + 1e-12 < baseline_metric["recall"]:
                continue
            if result["precision"] + 1e-12 < baseline_metric["precision"]:
                continue
            value = (
                result["f1"],
                result["precision"],
                result["recall"],
                -(remove_n + add_n),
            )
        elif mode == "f1":
            value = (
                result["f1"],
                result["recall"],
                result["precision"],
                -(remove_n + add_n),
            )
        else:
            raise ValueError(mode)
        candidates.append((value, remove_n, add_n, result))
    _, remove_n, add_n, inner_metric = max(candidates)
    return {
        "remove_n": remove_n,
        "add_n": add_n,
        "inner_metric": inner_metric,
        "inner_baseline": baseline_metric,
    }


def summary(values):
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


groups = sorted(
    {records[video].g for video in videos},
    key=lambda value: "null" if value is None else value,
)
outer_fold = {group: index % 5 for index, group in enumerate(groups)}
baseline_metric = metric(fixed["baseline"], videos)
started = time.time()
seed_results = []

for seed in SEEDS:
    # fit() reads this module-global value from its own runpy namespace.
    fit.__globals__["SEED"] = seed
    print(f"seed {seed} started", flush=True)
    config_results = {}
    for config_name, relations in RELATION_SETS.items():
        mode_selections = {
            "strict_joint": {},
            "f1": {},
        }
        fold_rows = {"strict_joint": [], "f1": []}
        for fold in range(5):
            train = [video for video in videos if outer_fold[records[video].g] != fold]
            test = [video for video in videos if outer_fold[records[video].g] == fold]
            inner_groups = sorted(
                {records[video].g for video in train},
                key=lambda value: "null" if value is None else value,
            )
            inner_fold = {group: index % 3 for index, group in enumerate(inner_groups)}
            inner_scores = {video: {} for video in train}
            for inner in range(3):
                inner_train = [video for video in train if inner_fold[records[video].g] != inner]
                inner_test = [video for video in train if inner_fold[records[video].g] == inner]
                model = fit(inner_train, relations)
                predicted = predict(model, inner_test, relations)
                for video in inner_test:
                    inner_scores[video] = predicted[video]

            choices = {
                mode: tune_policy(train, inner_scores, mode)
                for mode in mode_selections
            }
            outer_model = fit(train, relations)
            test_scores = predict(outer_model, test, relations)
            for mode, choice in choices.items():
                selected = apply_policy(
                    test,
                    test_scores,
                    choice["remove_n"],
                    choice["add_n"],
                )
                mode_selections[mode].update(selected)
                fold_metric = metric(selected, test)
                fold_rows[mode].append(
                    {
                        "fold": fold,
                        "test_videos": len(test),
                        "remove_n": choice["remove_n"],
                        "add_n": choice["add_n"],
                        "inner_metric": choice["inner_metric"],
                        "inner_baseline": choice["inner_baseline"],
                        "metric": fold_metric,
                    }
                )
            strict = fold_rows["strict_joint"][-1]
            print(
                f"seed={seed} config={config_name} fold={fold + 1}/5 "
                f"policy=-{strict['remove_n']}+{strict['add_n']} "
                f"R={strict['metric']['recall']:.3f} P={strict['metric']['precision']:.3f}",
                flush=True,
            )

        config_results[config_name] = {
            "relations": list(relations),
            "modes": {
                mode: {
                    "folds": fold_rows[mode],
                    "metric": metric(mode_selections[mode], videos),
                    "policy_counts": {
                        f"-{remove_n}+{add_n}": count
                        for (remove_n, add_n), count in Counter(
                            (row["remove_n"], row["add_n"])
                            for row in fold_rows[mode]
                        ).items()
                    },
                    "selection": {
                        video: sorted(mode_selections[mode][video])
                        for video in videos
                    },
                }
                for mode in mode_selections
            },
        }
    seed_results.append({"seed": seed, "configs": config_results})


aggregate = {}
for config_name in RELATION_SETS:
    aggregate[config_name] = {}
    for mode in ("strict_joint", "f1"):
        metrics = [
            result["configs"][config_name]["modes"][mode]["metric"]
            for result in seed_results
        ]
        aggregate[config_name][mode] = {
            key: summary([value[key] for value in metrics])
            for key in ("recall", "precision", "f1", "selected", "true_positive")
        }


result = {
    "task": "baseline-constrained route-hold reranking from start-time information only",
    "dataset": {
        "videos": len(videos),
        "groups": len(groups),
        "hold_nodes": sum(int(graph["hold_mask"].sum()) for graph in graphs.values()),
    },
    "baseline": baseline_metric,
    "seeds": list(SEEDS),
    "outer_validation": "5 group folds",
    "inner_validation": "3 group folds for remove/add policy selection",
    "policy_grid": {
        "remove_lowest_non_start_baseline": [0, 6],
        "add_highest_outside_baseline": [0, 4],
        "primary": "strict_joint: inner recall and precision must both be at least baseline",
    },
    "feature_audit": {
        "allowed": [
            "hold LCh colour",
            "hold center/size/confidence",
            "known start-hold identity",
            "start-relative geometry",
            "volume membership",
            "static hold relations",
            "team baseline candidate membership only in the postprocessor",
        ],
        "excluded": [
            "contacts.parquet",
            "moves.csv",
            "all post-start hand/foot contacts",
            "first-four touches",
            "touch order/quality/duration",
            "distance to future touched holds",
            "tape extracted across the climb",
        ],
    },
    "aggregate": aggregate,
    "runs": seed_results,
    "runtime_seconds": time.time() - started,
    "notes": [
        "This experiment reranks the existing 78.2/37.1 candidate set instead of replacing it.",
        "Start holds are never pruned.",
        "A pruned baseline candidate cannot be re-added by the outside-candidate rule.",
        "All hyperparameter choices are made on inner out-of-fold predictions only.",
    ],
}
OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(OUTPUT, flush=True)
print(json.dumps({"baseline": baseline_metric, "aggregate": aggregate, "runtime_seconds": result["runtime_seconds"]}, ensure_ascii=False, indent=2), flush=True)
