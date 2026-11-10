"""Build stance and move tables for every processed bundle, plus one corpus table.

Uses each bundle's experiments/com/com.parquet (run the batch with --com first). Bundles whose
camera motion is not static or registered (pan/zoom, unknown, or made before registration) are
skipped unless --include-moving, because their holds and limbs are not in one pixel frame. Exact duplicate videos (same content hash in the video id) are counted once.
Outputs: <bundle>/experiments/stances/{stances,moves}.csv and data/processed/_corpus/.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.contacts import UNKNOWN
from climbexp.stances import LIMBS, build_moves, build_stances, unknown_share


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--include-moving", action="store_true",
                        help="Also keep bundles whose camera motion is excluded (pan/zoom) or unknown")
    args = parser.parse_args()
    root = Path(load_config(args.config)["paths"]["output_dir"])
    out = root / "_corpus"
    out.mkdir(exist_ok=True)
    seen_hash, summary, all_stances, all_moves = set(), [], [], []
    for bundle in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        row = {"video_id": bundle.name}
        try:
            meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
            com_dir = bundle / "experiments" / "com"
            if not (com_dir / "com.parquet").is_file():
                row["status"] = "no_com"; summary.append(row); continue
            row["camera_motion"] = motion = meta.get("camera_motion")
            if motion not in ("static", "registered") and not args.include_moving:
                row["status"] = f"camera_{motion}"  # None = bundle made before registration: re-run with --reuse-pose
                summary.append(row); continue
            digest = bundle.name.rsplit("_", 1)[-1]  # after the camera check, so a skipped copy does not hide a usable one
            if digest in seen_hash:
                row["status"] = "duplicate"; summary.append(row); continue
            seen_hash.add(digest)
            com = pd.read_parquet(com_dir / "com.parquet")
            stature = json.loads((com_dir / "summary.json").read_text(encoding="utf-8"))["scale"]["stature_px"]
            limbs = pd.read_parquet(bundle / "limbs.parquet")
            holds = json.loads((bundle / "holds.json").read_text(encoding="utf-8"))
            stances = build_stances(com, limbs, holds, stature)
            if stances.empty:
                row["status"] = "no_stances"; summary.append(row); continue
            moves = build_moves(stances, com, stature)
            target = bundle / "experiments" / "stances"
            target.mkdir(parents=True, exist_ok=True)
            stances.to_csv(target / "stances.csv", index=False)
            moves.to_csv(target / "moves.csv", index=False)
            contacts_path = bundle / "experiments" / "contacts" / "contacts.parquet"
            share = unknown_share(stances, pd.read_parquet(contacts_path) if contacts_path.is_file() else None).set_index("limb")
            row.update(status="ok", stature_px=stature, n_stances=len(stances), n_moves=len(moves),
                       stance_time_s=float(stances.duration_s.sum()), duration_s=meta["duration_ms"] / 1000,
                       polygons=sum(bool(h.get("polygon_px")) for h in holds), holds=len(holds),
                       **{f"{l}_stance_unknown": share.loc[l, "stance_unknown"] for l in LIMBS},
                       **({f"{l}_frame_unknown": share.loc[l, "frame_unknown"] for l in LIMBS} if "frame_unknown" in share else {}),
                       all4_decided=float((stances.n_unknown == 0).mean()))
            all_stances.append(stances.assign(video_id=bundle.name))
            all_moves.append(moves.assign(video_id=bundle.name))
        except Exception as error:  # report and continue with the next bundle
            row["status"] = f"error: {type(error).__name__}: {error}"
        summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(out / "corpus_summary.csv", index=False, encoding="utf-8-sig")
    if all_stances:
        pd.concat(all_stances).to_csv(out / "stances.csv", index=False)
        pd.concat(all_moves).to_csv(out / "moves.csv", index=False)
    ok = table[table.status == "ok"]
    print(table.status.value_counts().to_string())
    if len(ok):
        print(f"\n{len(ok)} videos, {int(ok.n_stances.sum())} stances, {int(ok.n_moves.sum())} moves")
        cols = [c for c in table.columns if c.endswith("_unknown")]
        print("time-weighted unknown share (mean over videos):")
        print(ok[cols].mean().round(3).to_string())
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
