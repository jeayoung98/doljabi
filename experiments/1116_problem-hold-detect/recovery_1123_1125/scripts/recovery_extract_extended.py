from __future__ import annotations

from collections import defaultdict, deque
import json
import math
from pathlib import Path
import unicodedata

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


PROJECT = Path(r"C:\S15P31A203")
CACHE = PROJECT / ".venv"
BACKUP = Path(r"G:\내 드라이브\GPU서버_백업_1119")
OUT_DIR = BACKUP / "dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol"
RAW_DIR = Path(r"G:\내 드라이브\돌잡이_영상\03_작업완료")
LABELS_PATH = BACKUP / "dolj/lab_labels.csv"
TAPE_MODEL = CACHE / "tape_cpu/runs/all11e25/weights/best.pt"
OUTPUT = CACHE / "recovery_extended_features.json"
FRAME_COUNT = 6
TAPE_FRAME_POSITIONS = {0, 2, 5}
MIN_PIXELS = 20


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


baseline = load_json(CACHE / "recovery_baseline.json")
pairs = load_json(CACHE / "recovery_video_pairs.json")["selected_result"]["all_pairs"]
pair_by_auto = {row["auto_id"]: row for row in pairs}
raw_by_size = defaultdict(list)
for path in RAW_DIR.iterdir():
    if path.is_file():
        raw_by_size[path.stat().st_size].append(path)

labels = pd.read_csv(LABELS_PATH)
labels["file_name"] = labels.file_name.astype(str).map(lambda value: unicodedata.normalize("NFC", value))


def raw_path(video: str) -> Path:
    row = pair_by_auto[video]
    candidates = raw_by_size[int(row["size"])]
    if len(candidates) != 1:
        named = [path for path in candidates if path.name.casefold() == str(row["raw_name"]).casefold()]
        candidates = named or candidates
    if len(candidates) != 1:
        raise RuntimeError(f"raw path is not unique for {video}: {candidates}")
    return candidates[0]


def segments_of(video: str, meta: dict) -> np.ndarray:
    name = unicodedata.normalize("NFC", Path(meta["source_path"]).name)
    return labels[
        (labels.file_name == name) & labels.seg_type.isin(["move", "top"])
    ][["start_frame", "end_frame"]].to_numpy()


def frame_in_segments(values: np.ndarray, segments: np.ndarray) -> np.ndarray:
    if len(segments) == 0:
        return np.ones(len(values), bool)
    return (((values[:, None] >= segments[:, 0]) & (values[:, None] <= segments[:, 1])).any(axis=1))


def homography_lookup(bundle: Path, meta: dict):
    if meta.get("camera_motion") != "registered" or not (bundle / "camera.parquet").exists():
        return lambda frame: np.eye(3, dtype=np.float64)
    camera = pd.read_parquet(bundle / "camera.parquet").sort_values("frame_idx")
    cols = [f"h{i}" for i in range(9)]
    camera[cols] = camera[cols].ffill().bfill()
    frames = camera.frame_idx.to_numpy()
    matrices = camera[cols].to_numpy().reshape(-1, 3, 3)

    def get(frame: int):
        index = min(int(np.searchsorted(frames, frame)), len(frames) - 1)
        if index > 0 and frame - frames[index - 1] <= abs(frames[index] - frame):
            index -= 1
        return matrices[index]

    return get


def polygon_data(hold: dict, height: int, width: int):
    x0, y0, x1, y1 = hold["bbox_px"]
    polygon = np.asarray(hold.get("polygon_px") or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    bx0, by0 = np.maximum(np.floor(polygon.min(axis=0)).astype(int), 0)
    bx1, by1 = np.minimum(np.ceil(polygon.max(axis=0)).astype(int), [width - 1, height - 1])
    if bx1 <= bx0 or by1 <= by0:
        return None
    mask = np.zeros((by1 - by0 + 1, bx1 - bx0 + 1), np.uint8)
    cv2.fillPoly(mask, [np.round(polygon - (bx0, by0)).astype(np.int32)], 1)
    erosion = max(1, int(0.15 * min(mask.shape)))
    eroded = cv2.erode(mask, np.ones((2 * erosion + 1, 2 * erosion + 1), np.uint8))
    if eroded.sum() < MIN_PIXELS:
        eroded = mask
    ys, xs = np.nonzero(eroded)
    pad = max(8, int(0.15 * max(mask.shape)))
    ax0, ay0 = max(0, bx0 - pad), max(0, by0 - pad)
    ax1, ay1 = min(width - 1, bx1 + pad), min(height - 1, by1 + pad)
    local = np.zeros((ay1 - ay0 + 1, ax1 - ax0 + 1), np.uint8)
    cv2.fillPoly(local, [np.round(polygon - (ax0, ay0)).astype(np.int32)], 1)
    dilation = cv2.dilate(local, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    ring_y, ring_x = np.nonzero((dilation > 0) & (local == 0))
    return {
        "inside_y": ys + by0,
        "inside_x": xs + bx0,
        "ring_y": ring_y + ay0,
        "ring_x": ring_x + ax0,
        "bbox": np.asarray([bx0, by0, bx1, by1], np.float32),
    }


def robust_sample(values: np.ndarray, limit: int = 1200) -> np.ndarray:
    if len(values) <= limit:
        return values
    return values[np.linspace(0, len(values) - 1, limit).round().astype(int)]


def lch_from_lab(lab: np.ndarray):
    lightness = lab[:, 0] * 100.0 / 255.0
    a = lab[:, 1] - 128.0
    b = lab[:, 2] - 128.0
    chroma = np.hypot(a, b)
    return lightness, chroma, a, b


def same_colour(left, right):
    if left is None or right is None:
        return False
    if left[1] >= 12 and right[1] >= 12:
        distance = abs((left[2] - right[2] + 180) % 360 - 180)
        return distance <= 20
    return left[1] < 12 and right[1] < 12 and abs(left[0] - right[0]) <= 25


def contact_features(bundle: Path, segments: np.ndarray, hold_ids: set[str]):
    path = bundle / "experiments/contacts/contacts.parquet"
    result = {key: [0.0] * 4 for key in hold_ids}
    if not path.exists():
        return result
    frame = pd.read_parquet(path)
    frame = frame[frame.limb.isin(["LH", "RH"])].copy()
    if len(frame) == 0:
        return result
    frame = frame[frame_in_segments(frame.frame_idx.to_numpy(), segments)]
    frame["target"] = frame.hold_id.astype(str)
    inferred = frame.inferred_hold.notna()
    frame.loc[inferred, "target"] = frame.loc[inferred, "inferred_hold"].astype(str)
    frame = frame[frame.target.isin(hold_ids)]
    if len(frame) == 0:
        return result
    maximum = max(int(frame.groupby("target").size().max()), 1)
    for target, group in frame.groupby("target"):
        visibility = group.max_visibility.fillna(0).clip(0, 1).to_numpy(float)
        gap = group.gap_stature.fillna(0.25).clip(0, 1).to_numpy(float)
        speed = group.speed_stature_s.fillna(2.0).clip(0, 8).to_numpy(float)
        quality = visibility * np.exp(-4.0 * gap) / (1.0 + 0.25 * speed)
        result[str(target)] = [
            len(group) / maximum,
            float(np.median(quality)) if len(quality) else 0.0,
            float(group.limb.nunique() / 2.0),
            float(inferred.loc[group.index].mean()),
        ]
    return result


def hand_sequence(bundle: Path, segments: np.ndarray):
    path = bundle / "experiments/contacts/moves.csv"
    if not path.exists():
        return []
    try:
        moves = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return []
    moves = moves[moves.limb.isin(["LH", "RH"]) & ~moves.same_hold.astype(bool)].copy()
    if len(moves) == 0:
        return []
    moves = moves[frame_in_segments(moves.contact_frame.to_numpy(), segments)].sort_values("contact_ms")
    return list(dict.fromkeys(str(value) for value in moves.to_hold if str(value) not in {"none", "unknown", "nan"}))


def graph_features(hold_ids, centers, colours, starts, touched):
    ids = [key for key in hold_ids if key in centers]
    refs = [colours[key] for key in list(dict.fromkeys(starts)) + touched[:4] if key in colours]
    majority = None
    if refs:
        votes = [sum(same_colour(value, other) for other in refs) for value in refs]
        majority = refs[max(range(len(refs)), key=lambda index: (votes[index], -index))]
    eligible = {key for key in ids if majority is not None and key in colours and same_colour(colours[key], majority)}
    edges = {key: [] for key in eligible}
    for i, left in enumerate(ids):
        if left not in eligible:
            continue
        for right in ids[i + 1 :]:
            if right not in eligible:
                continue
            distance = math.dist(centers[left], centers[right])
            if distance <= 0.42:
                edges[left].append(right)
                edges[right].append(left)
    seeds = [key for key in list(dict.fromkeys(starts)) + touched[:4] if key in eligible]
    hops = {key: 999 for key in eligible}
    queue = deque()
    for key in seeds:
        if hops[key] > 0:
            hops[key] = 0
            queue.append(key)
    while queue:
        left = queue.popleft()
        for right in edges[left]:
            if hops[right] > hops[left] + 1:
                hops[right] = hops[left] + 1
                queue.append(right)
    out = {}
    for key in ids:
        degree = len(edges.get(key, []))
        hop = hops.get(key, 999)
        out[key] = [
            float(key in eligible),
            min(degree, 8) / 8.0,
            float(hop < 999),
            1.0 / (1.0 + hop) if hop < 999 else 0.0,
        ]
    return out


def rect_gap(left, right):
    dx = max(left[0] - right[2], right[0] - left[2], 0.0)
    dy = max(left[1] - right[3], right[1] - left[3], 0.0)
    return math.hypot(dx, dy)


def main():
    model = YOLO(str(TAPE_MODEL))
    output = {
        "feature_names": [
            "dist_L10", "dist_L25", "dist_L50", "dist_L75", "dist_L90",
            "dist_C10", "dist_C50", "dist_C90", "dist_ab_spread", "dist_texture_L_std",
            "dist_edge_density", "wall_delta_L", "wall_delta_C", "wall_delta_ab",
            "contact_support", "contact_quality", "contact_hands", "contact_inferred_share",
            "graph_colour_eligible", "graph_degree", "graph_reachable", "graph_hop_score",
            "tape_near_score", "tape_near_count", "tape_colour_distance_start", "tape_same_start",
        ],
        "per_video": {},
        "meta": {"frames_per_video": FRAME_COUNT, "tape_model": str(TAPE_MODEL), "tape_conf": 0.01},
    }
    videos = list(baseline["per_video"])
    for number, video in enumerate(videos, 1):
        data = baseline["per_video"][video]
        bundle = OUT_DIR / video
        meta = load_json(bundle / "meta.json")
        height, width = int(meta["height"]), int(meta["width"])
        hold_meta = load_json(bundle / "holds.json")
        hold_ids = {str(hold["hold_id"]) for hold in hold_meta}
        polygons = {str(hold["hold_id"]): polygon_data(hold, height, width) for hold in hold_meta}
        polygons = {key: value for key, value in polygons.items() if value is not None}
        skeleton = pd.read_parquet(bundle / "skeleton.parquet", columns=["frame_idx", "timestamp_ms", "x_px", "y_px", "visibility"])
        time_by_frame = skeleton.groupby("frame_idx").timestamp_ms.first()
        positions = np.unique(np.linspace(0, len(time_by_frame) - 1, FRAME_COUNT).round().astype(int))
        picked = [(int(time_by_frame.index[index]), float(time_by_frame.iloc[index])) for index in positions]
        segments = segments_of(video, meta)
        contacts = contact_features(bundle, segments, hold_ids)
        touched = hand_sequence(bundle, segments)
        centers = {str(key): tuple(value) for key, value in data["centers"].items()}
        colours = {str(key): tuple(value) for key, value in data["lch"].items()}
        starts = [str(key) for key in data["start"]]
        graph = graph_features(hold_ids, centers, colours, starts, touched)
        H = homography_lookup(bundle, meta)
        cap = cv2.VideoCapture(str(raw_path(video)))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        inside_values = defaultdict(list)
        wall_values = defaultdict(list)
        edge_values = defaultdict(list)
        tape_observations = defaultdict(list)
        for position, (frame_index, timestamp) in enumerate(picked):
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp)
            ok, image = cap.read()
            if not ok or image.shape[:2] != (height, width):
                continue
            matrix = H(frame_index)
            valid = np.ones((height, width), np.uint8)
            if not np.allclose(matrix, np.eye(3)):
                image = cv2.warpPerspective(image, matrix, (width, height))
                valid = cv2.warpPerspective(valid, matrix, (width, height))
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
            edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 70, 150) > 0
            person_rows = skeleton[(skeleton.frame_idx == frame_index) & (skeleton.visibility > 0.3)]
            person = None
            if len(person_rows):
                x0, y0, x1, y1 = person_rows.x_px.min(), person_rows.y_px.min(), person_rows.x_px.max(), person_rows.y_px.max()
                pad = 0.1 * max(x1 - x0, y1 - y0)
                person = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
            for key, polygon in polygons.items():
                ys, xs = polygon["inside_y"], polygon["inside_x"]
                keep = valid[ys, xs] > 0
                if person is not None:
                    keep &= ~((xs >= person[0]) & (xs <= person[2]) & (ys >= person[1]) & (ys <= person[3]))
                if keep.sum() >= max(MIN_PIXELS, len(ys) // 2):
                    inside_values[key].append(robust_sample(lab[ys[keep], xs[keep]]))
                    edge_values[key].append(float(edges[ys[keep], xs[keep]].mean()))
                ry, rx = polygon["ring_y"], polygon["ring_x"]
                ring_keep = valid[ry, rx] > 0
                if person is not None:
                    ring_keep &= ~((rx >= person[0]) & (rx <= person[2]) & (ry >= person[1]) & (ry <= person[3]))
                if ring_keep.sum() >= MIN_PIXELS:
                    wall_values[key].append(robust_sample(lab[ry[ring_keep], rx[ring_keep]], 600))
            if position in TAPE_FRAME_POSITIONS:
                prediction = model.predict(image, conf=0.01, imgsz=640, device="cpu", retina_masks=True, verbose=False, max_det=500)[0]
                if prediction.boxes is not None and len(prediction.boxes):
                    classes = prediction.boxes.cls.cpu().numpy().astype(int)
                    confidences = prediction.boxes.conf.cpu().numpy()
                    boxes = prediction.boxes.xyxy.cpu().numpy()
                    tape_indices = np.flatnonzero(classes == 2)
                    for tape_index in tape_indices:
                        box = boxes[tape_index]
                        confidence = float(confidences[tape_index])
                        tx0, ty0, tx1, ty1 = np.round(box).astype(int)
                        tx0, ty0 = max(tx0, 0), max(ty0, 0)
                        tx1, ty1 = min(tx1, width - 1), min(ty1, height - 1)
                        patch = lab[ty0 : ty1 + 1, tx0 : tx1 + 1]
                        tape_colour = np.median(patch.reshape(-1, 3), axis=0) if patch.size else np.zeros(3)
                        for key, polygon in polygons.items():
                            gap = rect_gap(polygon["bbox"], box) / height
                            if gap <= 0.12:
                                score = confidence * math.exp(-((gap / 0.05) ** 2))
                                tape_observations[key].append((score, confidence, tape_colour.tolist()))
        cap.release()
        raw = {}
        for key in hold_ids:
            pixels = np.concatenate(inside_values[key], axis=0) if inside_values[key] else np.empty((0, 3), np.float32)
            walls = np.concatenate(wall_values[key], axis=0) if wall_values[key] else np.empty((0, 3), np.float32)
            if len(pixels):
                L, C, a, b = lch_from_lab(pixels)
                colour_features = [
                    *np.quantile(L, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
                    *np.quantile(C, [0.1, 0.5, 0.9]).tolist(),
                    float(math.hypot(np.std(a), np.std(b))),
                    float(np.std(L)),
                    float(np.median(edge_values[key])) if edge_values[key] else 0.0,
                ]
                hold_median = np.median(pixels, axis=0)
            else:
                colour_features = [0.0] * 11
                hold_median = np.zeros(3)
            if len(walls) and len(pixels):
                wall_median = np.median(walls, axis=0)
                hL, hC, ha, hb = lch_from_lab(hold_median.reshape(1, 3))
                wL, wC, wa, wb = lch_from_lab(wall_median.reshape(1, 3))
                contrast = [float(abs(hL[0] - wL[0])), float(abs(hC[0] - wC[0])), float(math.hypot(ha[0] - wa[0], hb[0] - wb[0]))]
            else:
                contrast = [0.0, 0.0, 0.0]
            raw[key] = colour_features + contrast + contacts.get(key, [0.0] * 4) + graph.get(key, [0.0] * 4)
        start_tapes = []
        best_tape = {}
        for key in hold_ids:
            observations = tape_observations.get(key, [])
            if observations:
                chosen = max(observations, key=lambda row: row[0])
                best_tape[key] = chosen
                if key in starts:
                    start_tapes.append(chosen)
        for key in hold_ids:
            observations = tape_observations.get(key, [])
            near_score = max((row[0] for row in observations), default=0.0)
            near_count = min(len(observations), len(TAPE_FRAME_POSITIONS)) / max(len(TAPE_FRAME_POSITIONS), 1)
            colour_distance = 1.0
            same_start = 0.0
            if key in best_tape and start_tapes:
                candidate_colour = np.asarray(best_tape[key][2], float)
                distances = [float(np.linalg.norm(candidate_colour - np.asarray(row[2], float)) / 255.0) for row in start_tapes]
                colour_distance = min(distances)
                same_start = near_score * max(row[0] for row in start_tapes) * math.exp(-4.0 * colour_distance)
            raw[key] += [near_score, near_count, colour_distance, same_start]
        output["per_video"][video] = raw
        print(f"extended {number}/{len(videos)} {video} tape={sum(bool(tape_observations.get(key)) for key in hold_ids)}", flush=True)
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
