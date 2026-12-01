from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import runpy


CACHE = Path(r"C:\S15P31A203\.venv")
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(CACHE / "recovery_rank_experiment.py"))

extended = json.loads((CACHE / "recovery_extended_features.json").read_text(encoding="utf-8"))
rows_by_video = ns["rows_by_video"]
videos = ns["videos"]
records = ns["records"]
fixed = ns["fixed"]
original = {
    (video, row["key"]): list(row["features"])
    for video in videos
    for row in rows_by_video[video]
}


def set_features(indices):
    for video in videos:
        for row in rows_by_video[video]:
            values = extended["per_video"][video].get(row["key"], [0.0] * 26)
            row["features"] = original[(video, row["key"])] + [float(values[i]) for i in indices]


def logo_threshold_f1_selection():
    groups = sorted(
        {records[video].g for video in videos},
        key=lambda value: "null" if value is None else value,
    )
    selection = {video: set() for video in videos}
    choices = []
    for group in groups:
        train = [video for video in videos if records[video].g != group]
        test = [video for video in videos if records[video].g == group]
        model = ns["fit_logistic"](train)
        train_scores, _, train_rows = ns["predict"](model, train)
        test_scores, _, test_rows = ns["predict"](model, test)
        choice = ns["hybrid_train_choice"](
            train, train_scores, train_rows, "threshold_f1", 0.0
        )
        keep = ns["hybrid_test_keep"](
            test, test_scores, test_rows, "threshold_f1", choice
        )
        for row, chosen in zip(test_rows, keep):
            if chosen:
                selection[row["video"]].add(row["index"])
        choices.append(choice)
    return selection, choices


specs = {
    "contact": list(range(14, 18)),
    "distribution_contact": list(range(0, 18)),
    "contact_graph": list(range(14, 22)),
    "all_extended": list(range(26)),
}
individual_colours = sorted({records[video].c for video in videos})
colour_groups = {
    "vivid": ["빨강", "핑크", "보라", "주황", "노랑"],
    "blue_green": ["파랑", "초록", "연두"],
    "achromatic": ["검정", "흰색", "회색"],
}
result = {}
for name, indices in specs.items():
    set_features(indices)
    selection, choices = logo_threshold_f1_selection()
    result[name] = {
        "metrics": ns["selection_metrics"](selection),
        "choices": choices,
        "vs_baseline": ns["group_bootstrap_difference"](fixed["baseline"], selection),
        "vs_majority_add": ns["group_bootstrap_difference"](fixed["majority_add"], selection),
        "colour_metrics": {
            "individual": {
                colour or "unknown": ns["selection_metrics"](
                    selection, [video for video in videos if records[video].c == colour]
                )
                for colour in individual_colours
            },
            "groups": {
                group: ns["selection_metrics"](
                    selection, [video for video in videos if records[video].c in colours]
                )
                for group, colours in colour_groups.items()
            },
        },
    }
    metric = result[name]["metrics"]
    print(name, f"{metric['recall']:.6f}/{metric['precision']:.6f}")

path = CACHE / "recovery_balanced_compare.json"
path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(path)
