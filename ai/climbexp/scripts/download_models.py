"""Download official MediaPipe Pose Landmarker model assets."""
import argparse
from pathlib import Path
import sys
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climbexp.config import ROOT, load_config


def main() -> None:
    """Download selected variant(s), validating ZIP structure before replacing files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--variant", choices=["heavy", "full", "lite", "all"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    selected = args.variant or config["pose"]["variant"]
    variants = ["heavy", "full", "lite"] if selected == "all" else [selected]
    for variant in variants:
        destination = Path(config["paths"]["project_root"]) / "models" / f"pose_landmarker_{variant}.task"
        if args.variant is None:
            destination = Path(config["pose"]["model_path"])
        if destination.exists() and not args.force:
            if not zipfile.is_zipfile(destination):
                raise ValueError(f"Corrupt cached model: {destination}; use --force")
            print(f"Already downloaded: {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".task.part")
        try:
            url = config["models"]["download_url"].format(variant=variant)
            with urllib.request.urlopen(url, timeout=config["models"]["download_timeout_s"]) as response, temporary.open("wb") as handle:
                while block := response.read(1024 * 1024):
                    handle.write(block)
            if not zipfile.is_zipfile(temporary):
                raise ValueError("Downloaded model is not a valid MediaPipe task archive")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Downloaded: {destination}")


if __name__ == "__main__":
    main()
