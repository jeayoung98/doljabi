"""Extract a video into the stable climbing experiment bundle."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climbexp.config import ROOT, load_config
from climbexp.pipeline import extract_video


def main() -> None:
    """Parse CLI options; paths on the CLI are relative to the current directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--manual", type=Path, help="Override holds.manual_path")
    parser.add_argument("--weights", type=Path, help="Override holds.weights")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        for key, value in (("manual_path", args.manual), ("weights", args.weights)):
            if value is not None:
                config["holds"][key] = str(value.resolve())
        hold_mode = "manual" if config["holds"]["manual_path"] else f"YOLO CUDA device {config['holds']['device']}"
        print(f"Pose: MediaPipe {config['pose']['variant']} ({config['pose']['device']})")
        print(f"Holds: {hold_mode}")
        output = extract_video(args.video, config, force=args.force)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Extraction failed: {error}\n")
    print(f"Bundle ready: {output}")


if __name__ == "__main__":
    main()
