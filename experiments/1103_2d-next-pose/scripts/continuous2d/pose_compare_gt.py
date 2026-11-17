"""포즈 모델 비교 ①: 예전 물리 실험에서 사람이 고친 점(입력용)과의 거리.

정답 = 고친 점은 고친 위치, 목록에 없는 점은 MediaPipe 원래 위치(손 안 댄 점은 맞음으로 본다),
'안 보임'은 뺀다. 검증용(pose_fix_holdout.csv)은 7단계 채점용으로 남겨 두고 여기서 쓰지 않는다.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pose_common import GROUPS, IDX, MP_IDS, ROOT, load_rtm, pick_box, wb_to_ours  # noqa: E402

SRC = Path(r"C:\Users\SSAFY\Downloads\파일들")
VIDEO, TS_FILE = "20261026_202928.mp4", "fail_timestamps.csv"
OUT = ROOT / "out" / "pose_compare"
OUT.mkdir(parents=True, exist_ok=True)

fix = pd.read_csv(ROOT / "pose_fix_input.csv", encoding="utf-8-sig")
old = pd.read_csv(ROOT / "out" / "pose" / "pose_2d.csv")
old = old[(old.video == "fail") & (old.pose_idx == 0)]
frames = sorted(fix["프레임"].unique())

ts = [float(r[0]) for r in csv.reader(open(SRC / TS_FILE, encoding="utf-8-sig")) if r]
det, poses = load_rtm("cuda")

cap = cv2.VideoCapture(str(SRC / VIDEO))
start = frames[0] - 5
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
rows = []
for idx in range(start, frames[-1] + 1):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"frame {idx} read failed")
    if abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - ts[idx]) > 0.001:
        raise RuntimeError(f"frame {idx} time mismatch")
    if idx not in frames:
        continue
    o = old[old.frame == idx].set_index("landmark_id")
    hip = (o.loc[[23, 24], ["x_px", "y_px"]].to_numpy().mean(axis=0))
    box = pick_box(det(frame), prev_center=hip)
    preds = {}
    for name, pm in poses.items():
        kp, sc = pm(frame, bboxes=[box])
        preds[name] = wb_to_ours(kp[0], sc[0])
    f = fix[fix["프레임"] == idx].set_index("점번호")
    for m in MP_IDS[1:]:  # 코 빼고 몸·손·발
        if m in f.index:
            r = f.loc[m]
            if r["상태"] != "고침":
                continue  # 안 보임 등은 정답이 없음
            gt = np.array([r["고친x"], r["고친y"]], float)
            mp_err = float(np.hypot(r["원래x"] - gt[0], r["원래y"] - gt[1]))
            status = "고침"
        else:
            gt = o.loc[m, ["x_px", "y_px"]].to_numpy(float)
            mp_err = 0.0
            status = "손 안 댐"
        grp = next(g for g, ms in GROUPS.items() if m in ms)
        row = dict(frame=idx, mp_id=m, group=grp, status=status, gt_x=gt[0], gt_y=gt[1], MediaPipe=mp_err)
        for name, p in preds.items():
            row[name] = float(np.hypot(*(p[IDX[m], :2] - gt)))
        rows.append(row)

R = pd.DataFrame(rows)
R.to_csv(OUT / "gt_points.csv", index=False, encoding="utf-8-sig")
models = ["MediaPipe", "RTMW-l", "DWPose-l"]
torso = float(np.median([np.hypot(*(old[(old.frame == fr) & (old.landmark_id.isin([11, 12]))][["x_px", "y_px"]].mean().to_numpy()
                                    - old[(old.frame == fr) & (old.landmark_id.isin([23, 24]))][["x_px", "y_px"]].mean().to_numpy()))
                         for fr in frames]))

def summ(df):
    out = {}
    for mname in models:
        e = df[mname]
        out[mname] = f"중앙값 {e.median():5.1f}px | 평균 {e.mean():5.1f}px | 10px 안 {(e <= 10).mean()*100:5.1f}% | 20px 안 {(e <= 20).mean()*100:5.1f}%"
    return out

lines = [f"프레임 {len(frames)}장, 정답 점 {len(R)}개 (고침 {int((R.status=='고침').sum())}, 손 안 댐 {int((R.status=='손 안 댐').sum())})",
         f"참고: 이 영상 몸통 길이 약 {torso:.0f}px", ""]
for title, df in [("전체", R), ("고친 점만 (MediaPipe가 틀린 곳)", R[R.status == "고침"]), ("손 안 댄 점만", R[R.status == "손 안 댐"])]:
    lines.append(f"== {title} (n={len(df)})")
    for k, v in summ(df).items():
        lines.append(f"  {k:9s} {v}")
    lines.append("")
lines.append("== 부위별 중앙값 px (전체)")
lines.append(R.groupby("group")[models].median().round(1).to_string())
lines.append("")
lines.append("== 부위별 중앙값 px (고친 점만)")
lines.append(R[R.status == "고침"].groupby("group")[models].median().round(1).to_string())
(OUT / "gt_summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("done", len(R))
