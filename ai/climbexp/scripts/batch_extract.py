"""Extract every video in a folder (optionally run the CM experiment on each bundle)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climbexp.batch import find_videos, load_climbers, run_batch
from climbexp.config import ROOT, load_config


def main() -> None:
    """CLI paths are relative to the current directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=ROOT / "videos", help="Folder of videos (default: videos/)")
    parser.add_argument("--recursive", action="store_true", help="Include subfolders")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="Re-extract bundles that already exist")
    parser.add_argument("--reuse-pose", action="store_true",
                        help="Redo camera registration, holds and QA from each bundle's saved landmarks (no MediaPipe)")
    parser.add_argument("--com", action="store_true", help="Also run the centre-of-mass experiment")
    parser.add_argument("--com-video", action="store_true", help="Also write the CM overlay video (slow)")
    parser.add_argument("--contacts", action="store_true", help="Also label limb-hold contact states")
    parser.add_argument("--contacts-video", action="store_true", help="Also write the contact overlay video (slow)")
    parser.add_argument("--sex", choices=["male", "female"], default="male", help="Default de Leva table")
    parser.add_argument("--climbers", type=Path, help="CSV: video,sex,height_m (per-video body specs)")
    parser.add_argument("--dry-run", action="store_true", help="List the videos and stop")
    args = parser.parse_args()
    videos = find_videos(args.videos, args.recursive)
    if not videos:
        parser.exit(2, f"No videos in {args.videos}\n")
    print(f"{len(videos)} videos in {args.videos}")
    if args.dry_run:
        for video in videos:
            print(" ", video)
        return
    config = load_config(args.config)
    run_batch(videos, config, force=args.force, com=args.com, com_video=args.com_video,
              contacts=args.contacts, contacts_video=args.contacts_video,
              sex=args.sex, climbers=load_climbers(args.climbers), reuse_pose=args.reuse_pose)


if __name__ == "__main__":
    main()
