"""Test-10 QA: per bundle, how the extraction looks inside the hand-labelled move segments.

Run from ~/dolj/climb-exp-nm: python climbexp_nm_qa.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/processed")
labels = pd.read_csv("data/labels/dolj_labels.csv")
report = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "_batch").glob("report_*.csv"))]).drop_duplicates("video_id", keep="last")
rows = []
for b in sorted(p for p in ROOT.iterdir() if (p / "meta.json").exists()):
    meta = json.loads((b / "meta.json").read_text())
    src = Path(meta["source_path"]).name
    segs = labels[(labels.file_name == src) & labels.seg_type.notna()]
    if not (report.video_id == b.name).any():
        continue  # still running: bundle moved in before its report row
    rep = report[report.video_id == b.name].iloc[0]
    row = dict(video=src[:28], verdict=segs.verdict.iloc[0] if len(segs) else "?", status=rep.status,
               camera=rep.get("camera_motion"), holds=rep.hold_count, pose_miss=round(rep.failed_frame_fraction, 2))
    c = b / "experiments/contacts"
    if rep.status != "ok" or not (c / "moves.csv").exists():
        rows.append(row)
        continue
    frames = np.arange(meta["n_frames"])
    in_move = np.zeros(len(frames), bool)
    for s in segs[segs.seg_type == "move"].itertuples():
        in_move[int(s.start_frame):int(s.end_frame) + 1] = True
    con = pd.read_parquet(c / "contacts.parquet")
    hands = con[con.limb.isin(["LH", "RH"]) & in_move[con.frame_idx.clip(0, len(frames) - 1)]]
    moves = pd.read_csv(c / "moves.csv")
    limbs = pd.read_parquet(b / "limbs.parquet").set_index(["frame_idx", "limb"])[["x_px", "y_px"]]
    a = limbs.reindex(list(zip(moves.release_frame, moves.limb))).to_numpy()
    z = limbs.reindex(list(zip(moves.contact_frame, moves.limb))).to_numpy()
    travel = np.linalg.norm(z - a, axis=1) / rep.stature_px
    inside = in_move[moves.contact_frame.clip(0, len(frames) - 1)]
    move_min = in_move.sum() / meta["fps_nominal"] / 60
    row.update(move_s=round(move_min * 60), hand_hidden=round((hands.hold_id == "unknown").mean(), 2),
               moves_in=int(inside.sum()), moves_out=int((~inside).sum()),
               real_in=int((inside & (travel > 0.1)).sum()), travel_nan=int(np.isnan(travel[inside]).sum()),
               real_per_min=round((inside & (travel > 0.1)).sum() / max(move_min, 1e-9), 1))
    rows.append(row)
out = pd.DataFrame(rows)
print(out.to_string(index=False))
ok = out[out.status == "ok"]
print(f"\nok {len(ok)}/{len(out)}, real moves in segments {ok.real_in.sum()}, "
      f"median hand hidden {ok.hand_hidden.median()}, median real/min {ok.real_per_min.median()}")
out.to_csv("qa_test10.csv", index=False)
