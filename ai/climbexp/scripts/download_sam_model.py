"""Download SAM weights for hold outlines (MobileSAM default, SAM2.1 optional)."""
import argparse
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climbexp.config import ROOT, load_config

BASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"


def main() -> None:
    """Download atomically to holds.segmenter.weights (file name picks the model)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--name", help="Override file name, e.g. sam2.1_b.pt")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    destination = Path(load_config(args.config)["holds"]["segmenter"]["weights"])
    if args.name:
        destination = destination.with_name(args.name)
    if destination.exists() and not args.force:
        print(f"Already downloaded: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        request = urllib.request.Request(BASE_URL + destination.name, headers={"User-Agent": "climb-exp/0.1"})
        with urllib.request.urlopen(request, timeout=300) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if temporary.stat().st_size < 10_000_000:
            raise ValueError("Downloaded SAM model is unexpectedly small")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded: {destination}")


if __name__ == "__main__":
    main()
