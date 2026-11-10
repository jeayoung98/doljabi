"""Create clearly labeled synthetic inputs for the real-model CLI smoke run."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climbexp.config import ROOT
from climbexp.sample import create_sample

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotated", action="store_true")
    args = parser.parse_args()
    video, manual = create_sample(ROOT / "data/raw", args.rotated)
    print(f"Video: {video}\nManual holds: {manual}")
