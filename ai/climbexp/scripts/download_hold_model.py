"""Download the default FreeClimbs YOLOv8 hold detector."""
import argparse
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climbexp.config import ROOT, load_config

MODEL_URL = (
    "https://huggingface.co/jwlarocque/yolov8n-freeclimbs-detect-2/resolve/main/"
    "yolov8n-freeclimbs-detect-2.pt?download=true"
)


def main() -> None:
    """Download atomically to the configured holds.weights path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    destination = Path(config["holds"]["weights"])
    if destination.exists() and not args.force:
        print(f"Already downloaded: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "climb-exp/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if temporary.stat().st_size < 1_000_000:
            raise ValueError("Downloaded hold model is unexpectedly small")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded: {destination}")


if __name__ == "__main__":
    main()
