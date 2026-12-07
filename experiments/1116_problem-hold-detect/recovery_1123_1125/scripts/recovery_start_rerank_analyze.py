from __future__ import annotations

import contextlib
import io
import json
import runpy
from pathlib import Path

import numpy as np


PROJECT = Path(r"C:\S15P31A203")
CACHE = PROJECT / ".venv"
SOURCE = CACHE / "recovery_start_rerank_proper.json"
OUTPUT = CACHE / "recovery_start_rerank_analysis.json"
N_BOOT = 10000

with contextlib.redirect_stdout(io.StringIO()):
    clean = runpy.run_path(str(CACHE / "recovery_start_graph_clean.py"))

rank = clean["ns"]
records = clean["records"]
videos = clean["videos"]
fixed = rank["fixed"]
result = json.loads(SOURCE.read_text(encoding="utf-8"))
groups = sorted(
    {records[video].g for video in videos},
    key=lambda value: "null" if value is None else value,
)
by_group = {
    group: [video for video in videos if records[video].g == group]
    for group in groups
}


def counts(selection, group):
    human = found = selected = 0
    for video in by_group[group]:
        rec = records[video]
        chosen = selection[video]
        human += len(rec.clicked) + rec.und
        found += len(rec.clicked & chosen)
        selected += len(chosen)
    return np.asarray([human, found, selected], np.float64)


def measures(values):
    human, found, selected = values
    recall = found / human if human else 0.0
    precision = found / selected if selected else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return np.asarray([recall, precision, f1])


baseline_by_group = np.stack([counts(fixed["baseline"], group) for group in groups])
seed_selections = []
seed_points = []
for run in result["runs"]:
    raw = run["configs"]["full_static_graph"]["modes"]["strict_joint"]
    selection = {video: set(indices) for video, indices in raw["selection"].items()}
    seed_selections.append(selection)
    seed_points.append(
        {
            "seed": run["seed"],
            "metric": raw["metric"],
            "policy_counts": raw["policy_counts"],
            "true_positive_delta": raw["metric"]["true_positive"] - result["baseline"]["true_positive"],
        }
    )

model_by_seed_group = np.stack(
    [np.stack([counts(selection, group) for group in groups]) for selection in seed_selections]
)
rng = np.random.default_rng(20261125)
deltas = np.zeros((N_BOOT, len(seed_selections), 3), np.float64)
for index in range(N_BOOT):
    sample = rng.integers(0, len(groups), size=len(groups))
    base = measures(baseline_by_group[sample].sum(axis=0))
    for seed_index in range(len(seed_selections)):
        model = measures(model_by_seed_group[seed_index, sample].sum(axis=0))
        deltas[index, seed_index] = model - base

mean_seed_delta = deltas.mean(axis=1)
deployment_delta = deltas[
    np.arange(N_BOOT),
    rng.integers(0, len(seed_selections), size=N_BOOT),
]


def interval(values):
    names = ("recall", "precision", "f1")
    return {
        name: {
            "mean_delta": float(values[:, column].mean()),
            "ci95": [
                float(np.quantile(values[:, column], 0.025)),
                float(np.quantile(values[:, column], 0.975)),
            ],
            "probability_above_zero": float(np.mean(values[:, column] > 0)),
        }
        for column, name in enumerate(names)
    }


analysis = {
    "comparison": "full_static_graph strict_joint versus 78.2/37.1 baseline",
    "groups": len(groups),
    "bootstrap_repetitions": N_BOOT,
    "per_seed": seed_points,
    "group_bootstrap_mean_over_five_seeds": interval(mean_seed_delta),
    "group_and_random_training_seed_bootstrap": interval(deployment_delta),
    "interpretation_rule": "A 95% interval crossing zero is not evidence of a reliable improvement.",
}
OUTPUT.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
print(OUTPUT)
print(json.dumps(analysis, ensure_ascii=False, indent=2))
