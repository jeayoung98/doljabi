from __future__ import annotations

from collections import defaultdict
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
GROOT = Path(r"G:\내 드라이브")
BACKUP = GROOT / "GPU서버_백업_1119"
OUT_DIR = BACKUP / "dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol"
LABELS_PATH = BACKUP / "dolj/lab_labels.csv"
TEAM_DIR = BACKUP / "dolj/team_cross/run"
EXP_DIR = PROJECT / "experiments/1116_problem-hold-detect"
LIMBS = ["LH", "RH", "LF", "RF"]
NONE = "none"
TOP_MIN_FRAMES = 5
FREE = -1


def module_from(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eph = module_from(EXP_DIR / "eval_problem_holds.py", "eval_problem_holds_recovery")
iph = module_from(EXP_DIR / "improve_problem_holds.py", "improve_problem_holds_recovery")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def segments_of(video: str, labels: pd.DataFrame) -> np.ndarray:
    meta = load_json(OUT_DIR / video / "meta.json")
    source = unicodedata.normalize("NFC", Path(meta["source_path"]).name)
    return labels[
        (labels.file_name == source) & labels.seg_type.isin(["move", "top"])
    ][["start_frame", "end_frame"]].to_numpy()


def observed_start(video: str, hold_ids: list[str], segs: np.ndarray) -> tuple[str, str]:
    contacts = pd.read_parquet(
        OUT_DIR / video / "experiments/contacts/contacts.parquet",
        columns=["frame_idx", "limb", "hold_id", "inferred_hold"],
    )
    contacts = contacts.assign(
        h=contacts.hold_id.where(contacts.inferred_hold.isna(), contacts.inferred_hold)
    )
    frame = contacts.frame_idx.to_numpy()[:, None]
    contacts = contacts[
        ((frame >= segs[:, 0]) & (frame <= segs[:, 1])).any(axis=1)
    ]
    wall_index = {hold_id: i for i, hold_id in enumerate(hold_ids)}
    states = contacts.pivot(index="frame_idx", columns="limb", values="h").reindex(
        columns=LIMBS
    )
    hands_ok = states[["LH", "RH"]].isin(hold_ids).all(axis=1)
    feet_ok = (
        states[["LF", "RF"]].isin(hold_ids)
        | (states[["LF", "RF"]] == NONE)
    ).all(axis=1)
    pair = (states.LH + "|" + states.RH).where(hands_ok)
    run = (pair != pair.shift()).cumsum()
    for _, group in pair[hands_ok].groupby(run[hands_ok]):
        valid = group.index[feet_ok.loc[group.index]]
        if len(group) >= TOP_MIN_FRAMES and len(valid):
            row = states.loc[valid[0]]
            state = tuple(
                wall_index[row[limb]] if row[limb] in wall_index else FREE
                for limb in LIMBS
            )
            return hold_ids[state[0]], hold_ids[state[1]]
    raise RuntimeError(f"No observed start stance: {video}")


VOL_RATIO, NOTCH_FILL, NOTCH_SHARE, TOUCH, VOL_MIN = 2.0, 0.5, 0.3, 0.25, 4.0


def carried(holds_json: list[dict]) -> dict:
    polygons = {
        hold["hold_id"]: np.asarray(hold["polygon_px"], np.float32)
        for hold in holds_json
        if hold.get("polygon_px") and len(hold["polygon_px"]) >= 3
    }
    areas = {key: cv2.contourArea(poly) for key, poly in polygons.items()}
    floor = VOL_MIN * np.median(list(areas.values())) if areas else 0.0
    low = {key: poly.min(axis=0) for key, poly in polygons.items()}
    high = {key: poly.max(axis=0) for key, poly in polygons.items()}
    result = {}
    for volume, volume_poly in polygons.items():
        if areas[volume] < floor:
            continue
        dilation = max(3.0, 0.03 * np.sqrt(areas[volume]))
        origin, end = low[volume] - dilation, high[volume] + dilation
        candidates = [
            key
            for key in polygons
            if key != volume
            and areas[key] * VOL_RATIO <= areas[volume]
            and (low[key] <= end).all()
            and (high[key] >= origin).all()
        ]
        if not candidates:
            continue
        shape = tuple(np.ceil(end - origin).astype(int)[::-1] + 1)

        def fill(poly):
            return cv2.fillPoly(
                np.zeros(shape, np.uint8),
                [np.round(poly - origin).astype(np.int32)],
                1,
            ).astype(bool)

        volume_mask = fill(volume_poly)
        notch = fill(cv2.convexHull(volume_poly)[:, 0]) & ~volume_mask
        n_components, component_labels = cv2.connectedComponents(notch.astype(np.uint8))
        masks = {key: fill(polygons[key]) for key in candidates}
        combined = np.logical_or.reduce(list(masks.values()))
        held = np.bincount(
            component_labels[combined & notch], minlength=n_components
        )
        good = held >= NOTCH_FILL * np.bincount(
            component_labels.ravel(), minlength=n_components
        )
        good[0] = False
        kernel_size = 2 * int(dilation) + 1
        near = cv2.dilate(
            volume_mask.astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8)
        ).astype(bool)
        on = set()
        for key in candidates:
            mask = masks[key]
            center = tuple(map(float, polygons[key].mean(axis=0)))
            if cv2.pointPolygonTest(volume_poly, center, False) >= 0:
                on.add(key)
            elif mask.any() and (good[component_labels] & mask).sum() >= NOTCH_SHARE * mask.sum():
                edge = cv2.polylines(
                    np.zeros(shape, np.uint8),
                    [np.round(polygons[key] - origin).astype(np.int32)],
                    True,
                    1,
                ).astype(bool)
                if edge.sum() and (edge & near).sum() >= TOUCH * edge.sum():
                    on.add(key)
        if on:
            result[volume] = on
    return result


pairs_data = load_json(CACHE / "recovery_video_pairs.json")
pairs = pairs_data["selected_result"]["done_pairs"]
team = load_json(TEAM_DIR / "holds_route.json")
holds = load_json(OUT_DIR / "_nextmove/holds.json")
lab = load_json(OUT_DIR / "_nextmove/hold_lab.json")
labels = pd.read_csv(LABELS_PATH)
labels["file_name"] = labels.file_name.astype(str).map(
    lambda value: unicodedata.normalize("NFC", value)
)
samples = np.load(OUT_DIR / "_nextmove/samples.npz")
video_group = {}
for video, group in zip(samples["video"], samples["group"]):
    video_group.setdefault(str(video), str(group))


records = {}
for number, pair in enumerate(pairs, 1):
    human_id = pair["human_id"]
    video = pair["auto_id"]
    bundle = OUT_DIR / video
    video_holds = holds[video]
    segment_rows = segments_of(video, labels)
    start = observed_start(video, list(video_holds), segment_rows)
    outlines = eph.outlines(bundle)
    outline_index = {hold["id"]: index for index, hold in enumerate(outlines)}
    clicked, undetected = eph.human_holds(team[human_id]["holds"], outlines)
    colours = lab.get(video, {})
    meta = load_json(bundle / "meta.json")
    width, height = meta["width"], meta["height"]
    centers = {}
    for hold in outlines:
        polygon = np.asarray(hold["P"])
        centers[hold["id"]] = (
            float(polygon[:, 0].mean() * width / height),
            float(polygon[:, 1].mean()),
        )
    records[video] = NS(
        a=video,
        v=human_id,
        g=video_group.get(video),
        c=(team[human_id].get("color") or "").strip(),
        hv=video_holds,
        start=start,
        lc={key: iph.lch(colours[key]) for key in video_holds if key in colours},
        vol=carried(load_json(bundle / "holds.json")),
        idx=outline_index,
        cen=centers,
        clicked=clicked,
        und=len(undetected),
        n=len(outlines),
    )
    if number % 10 == 0 or number == len(pairs):
        print(f"loaded {number}/{len(pairs)}", flush=True)


videos = list(records)
recall, precision, f1, mean_list = iph.score(records, videos, iph.BASE)
selected = {video: iph.select(records[video], iph.BASE) for video in videos}
human_total = sum(len(records[video].clicked) + records[video].und for video in videos)
undetected_total = sum(records[video].und for video in videos)
true_positive = sum(
    len(records[video].clicked & selected[video]) for video in videos
)
selected_total = sum(len(selected[video]) for video in videos)


groups = sorted(
    set(records[video].g for video in videos),
    key=lambda group: "null" if group is None else group,
)
fold_of = {group: index % 2 for index, group in enumerate(groups)}


def aggregate(subset):
    return iph.score(records, subset, iph.BASE)


folds = {}
for fold in (0, 1):
    subset = [video for video in videos if fold_of[records[video].g] == fold]
    r, p, f, n = aggregate(subset)
    folds[str(fold)] = {
        "videos": len(subset),
        "recall": r,
        "precision": p,
        "f1": f,
        "mean_list": n,
    }


colour_groups = {
    "vivid": ["빨강", "핑크", "보라", "주황", "노랑"],
    "bg": ["파랑", "초록", "연두"],
    "dark": ["검정", "흰색"],
}
by_colour = {}
for name, colours in colour_groups.items():
    subset = [video for video in videos if records[video].c in colours]
    r, p, f, n = aggregate(subset)
    by_colour[name] = {
        "videos": len(subset),
        "recall": r,
        "precision": p,
        "f1": f,
        "mean_list": n,
    }


strict_human = strict_found = strict_selected = 0
per_video = {}
for video in videos:
    record = records[video]
    bundle_outlines = eph.outlines(OUT_DIR / video)
    strict_clicked, strict_undetected = eph.human_holds(
        team[record.v]["holds"], bundle_outlines, tol=0
    )
    strict_human += len(strict_clicked) + len(strict_undetected)
    strict_found += len(strict_clicked & selected[video])
    strict_selected += len(selected[video])
    per_video[video] = {
        "human_id": record.v,
        "group": record.g,
        "colour": record.c,
        "start": list(record.start),
        "clicked": sorted(record.clicked),
        "undetected": record.und,
        "selected": sorted(selected[video]),
        "n_holds": record.n,
        "centers": record.cen,
        "lch": {key: list(value) for key, value in record.lc.items()},
        "volumes": {str(key): sorted(value) for key, value in record.vol.items()},
    }


result = {
    "videos": len(videos),
    "human_holds": human_total,
    "undetected_human_holds": undetected_total,
    "true_positive": true_positive,
    "selected_total": selected_total,
    "recall": recall,
    "precision": precision,
    "f1": f1,
    "mean_list": mean_list,
    "folds": folds,
    "colour_groups": by_colour,
    "strict": {
        "human_holds": strict_human,
        "true_positive": strict_found,
        "selected_total": strict_selected,
        "recall": strict_found / strict_human,
        "precision": strict_found / strict_selected,
    },
    "per_video": per_video,
}
(CACHE / "recovery_baseline.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)


print(
    json.dumps(
        {key: value for key, value in result.items() if key != "per_video"},
        ensure_ascii=False,
        indent=2,
    )
)
