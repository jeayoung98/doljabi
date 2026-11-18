"""저장해 둔 샘플 좌표(sample_XX.npz, hands_XX.npz)로 지표만 다시 계산한다. 영상은 안 읽는다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pose_compare_sample import OUT, metrics  # noqa: E402

items = pd.read_csv(OUT / "sample_videos.csv").to_dict("records")
rows = []
for k, it in enumerate(items, 1):
    f = OUT / f"sample_{k:02d}.npz"
    if not f.exists():
        continue
    arrs = dict(np.load(f))
    h = OUT / f"hands_{k:02d}.npz"
    if h.exists():
        hz = np.load(h)
        arrs["MediaPipe+손"] = hz["MediaPipe_hand"]
        arrs["RTMW-l+손"] = hz["RTMW_hand"]
    for m, a in arrs.items():
        row = dict(file=it["file"], worker=it["worker"], model=m)
        row.update(metrics(a))
        rows.append(row)
R = pd.DataFrame(rows)
R.to_csv(OUT / "rescore_metrics.csv", index=False, encoding="utf-8-sig")
cols = ["miss_pct", "lr_per1k", "hand_flick_per1k", "foot_flick_per1k", "jitter_pct", "drop_pct"]
order = [m for m in ["MediaPipe", "RTMW-l", "DWPose-l", "MediaPipe+손", "RTMW-l+손"] if m in set(R.model)]
lines = [f"영상 {R.file.nunique()}개", "", "== 평균 (영상별 값의 평균)", R.groupby("model")[cols].mean().round(2).reindex(order).to_string(),
         "", "== 중앙값", R.groupby("model")[cols].median().round(2).reindex(order).to_string()]
(OUT / "rescore_summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("done")
