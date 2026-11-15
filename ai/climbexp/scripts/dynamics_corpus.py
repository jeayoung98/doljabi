"""Label every corpus move static / gray / deadpoint / feet_cut / dyno / artifact / unknown (climbexp.dynamics).

Reads data/processed/_corpus/{moves,stances,corpus_summary}.csv and each bundle's CM and limb tracks.
Writes _corpus/moves_dynamics.csv (moves.csv plus move_type and cues) and prints the shares.
Run after scripts/stance_corpus.py.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.dynamics import DEFAULTS, classify_move, com_track, floor_y, limb_speeds, torso_scale


def main() -> None:
    root = Path(load_config(ROOT / "configs/default.yaml")["paths"]["output_dir"])
    corpus = root / "_corpus"
    moves = pd.read_csv(corpus / "moves.csv")
    stances = pd.read_csv(corpus / "stances.csv").set_index(["video_id", "stance_id"])
    summary = pd.read_csv(corpus / "corpus_summary.csv", encoding="utf-8-sig").set_index("video_id")
    rows = []
    for vid, group in moves.groupby("video_id"):
        com = pd.read_parquet(root / vid / "experiments/com/com.parquet")
        stature = summary.loc[vid, "stature_px"]
        track = com_track(com, stature, DEFAULTS)
        raw_limbs = pd.read_parquet(root / vid / "limbs.parquet")
        limbs = limb_speeds(raw_limbs, stature, DEFAULTS)
        fps = 1000 / np.median(np.diff(np.sort(com.timestamp_ms.unique())))
        torso = torso_scale(pd.read_parquet(root / vid / "skeleton.parquet", columns=["frame_idx", "landmark_id", "x_px", "y_px"]))
        torso = torso / torso.median()
        feet = raw_limbs[raw_limbs.limb.isin(["LF", "RF"]) & (raw_limbs.visibility >= 0.5)]
        foot_height = ((floor_y(raw_limbs) - feet.groupby("frame_idx").y_px.max()) / stature)  # lowest foot above the floor
        for mv in group.itertuples():
            a, b = stances.loc[(vid, mv.from_stance)], stances.loc[(vid, mv.to_stance)]
            rows.append({"video_id": vid, "from_stance": mv.from_stance, "camera_motion": summary.loc[vid, "camera_motion"],
                         **classify_move(track, limbs, int(a.end_frame), int(b.start_frame), fps, torso=torso, foot_height=foot_height)})
    out = moves.merge(pd.DataFrame(rows), on=["video_id", "from_stance"])
    out.to_csv(corpus / "moves_dynamics.csv", index=False)
    order = ["static", "gray", "deadpoint", "feet_cut", "dyno", "ground", "other_person", "artifact", "unknown"]
    share = lambda s: s.value_counts().reindex(order, fill_value=0)
    table = pd.DataFrame({"all": share(out.move_type), "single_limb": share(out[out.n_changed == 1].move_type),
                          "multi_limb": share(out[out.n_changed >= 2].move_type), "no_change": share(out[out.n_changed == 0].move_type),
                          "static_camera": share(out[out.camera_motion == "static"].move_type),
                          "registered_camera": share(out[out.camera_motion == "registered"].move_type)})
    print(f"{len(out)} moves from {out.video_id.nunique()} videos\n")
    print(table.to_string())
    print("\nshare (%)\n" + (100 * table / table.sum()).round(1).to_string())
    print(f"\nWrote {corpus / 'moves_dynamics.csv'}")


if __name__ == "__main__":
    main()
