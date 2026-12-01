from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re


CACHE = Path(r"C:\S15P31A203\.venv")
GROOT = Path(r"G:\내 드라이브")
BACKUP = GROOT / "GPU서버_백업_1119"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_stem(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"^Copy of ", "", stem)
    return stem


def auto_stem(key: str) -> str:
    return re.sub(r"_[0-9a-f]{8}$", "", key)


human_map = load_json(CACHE / "recovery_human_video_map.json")
# The pose archive reports the downscaled processing resolution (1920x1080),
# while this one source is a 4K original. Visual frame and click-outline matching
# both identify IMG_7081.MOV; keep the correction explicit and reproducible.
human_map["v0cc0a233ff7"].update(
    {
        "path": str(GROOT / "돌잡이_영상/03_작업완료/IMG_7081.MOV"),
        "size": 234230145,
        "mae": 31.664230346679688,
        "rotation": "cw",
    }
)
auto = load_json(BACKUP / "dolj/team_auto_colour/run/holds_route.json")
human = load_json(BACKUP / "dolj/team_cross/run/holds_route.json")
regions = load_json(BACKUP / "dolj/team_cross/run/holds_route_regions.json")

auto_by_stem: dict[str, list[str]] = defaultdict(list)
for key in auto:
    auto_by_stem[auto_stem(key)].append(key)


roots = {
    "completed_only": [GROOT / "돌잡이_영상/03_작업완료"],
    "completed_and_old_upload": [
        GROOT / "돌잡이_영상/03_작업완료",
        GROOT / "김효정_로컬업로드(구)",
    ],
}


def inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def pair_for(selected_roots: list[Path]):
    raw_by_size: dict[int, list[str]] = defaultdict(list)
    video_extensions = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
    for root in selected_roots:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in video_extensions:
                raw_by_size[path.stat().st_size].append(path.name)

    pairs = []
    skipped = defaultdict(int)
    for human_id, match in human_map.items():
        names = raw_by_size.get(int(match["size"]), [])
        unique_names = sorted(set(names))
        if len(unique_names) != 1:
            skipped["raw_name_not_unique"] += 1
            continue

        raw_name = unique_names[0]
        candidates = auto_by_stem.get(source_stem(raw_name), [])
        if len(candidates) != 1:
            skipped["auto_not_unique"] += 1
            continue

        auto_id = candidates[0]
        if human_id not in human:
            skipped["missing_human"] += 1
            continue
        if human_id not in regions:
            skipped["missing_regions"] += 1
            continue

        done = bool(human[human_id].get("done"))
        pairs.append(
            {
                "human_id": human_id,
                "auto_id": auto_id,
                "raw_name": raw_name,
                "size": int(match["size"]),
                "mae": match.get("mae"),
                "rotation": match.get("rotation"),
                "done": done,
                "human_clicks": len(human[human_id].get("holds", [])),
            }
        )

    return {
        "roots": [str(p) for p in selected_roots],
        "all_pairs": sorted(pairs, key=lambda p: p["human_id"]),
        "done_pairs": sorted(
            (p for p in pairs if p["done"]), key=lambda p: p["human_id"]
        ),
        "skipped": dict(skipped),
    }


results = {name: pair_for(paths) for name, paths in roots.items()}
selected_name = min(
    results,
    key=lambda name: abs(len(results[name]["done_pairs"]) - 53),
)
output = {
    "selected": selected_name,
    "selected_result": results[selected_name],
    "alternatives": {
        name: {
            "all_pairs": len(result["all_pairs"]),
            "done_pairs": len(result["done_pairs"]),
            "human_clicks": sum(p["human_clicks"] for p in result["done_pairs"]),
            "skipped": result["skipped"],
        }
        for name, result in results.items()
    },
}

(CACHE / "recovery_video_pairs.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(
    json.dumps(
        {
            "selected": selected_name,
            "all_pairs": len(results[selected_name]["all_pairs"]),
            "done_pairs": len(results[selected_name]["done_pairs"]),
            "human_clicks": sum(
                p["human_clicks"] for p in results[selected_name]["done_pairs"]
            ),
            "alternatives": output["alternatives"],
        },
        ensure_ascii=False,
        indent=2,
    )
)
