"""포즈 모델 비교 ③: 몸 모델 + 손 전용 모델 조합.

몸 모델(MediaPipe heavy, RTMW-l)이 찾은 손목·팔꿈치로 손 부분을 원본 프레임에서 잘라
RTMPose-m hand(21점)를 돌리고, 손 3점(엄지 중간 마디, 검지·새끼 너클)만 바꿔 끼운다.
채점은 ①·②와 같다: 고친 정답 점 중 손 점과의 거리, 샘플 20개의 손 삼각형 뒤집힘.
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pose_common import IDX, ROOT, load_rtm, pick_box, wb_to_ours  # noqa: E402
from pose_compare_sample import VIDEO_DIR, metrics  # noqa: E402
from rtmlib import RTMPose  # noqa: E402

HAND_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip"
OUT = ROOT / "out" / "pose_compare"
IMG = OUT / "images_hands"
IMG.mkdir(parents=True, exist_ok=True)
# 손 21점 번호: 0 손목, 엄지 1~4, 검지 5~8, 새끼 17~20
HAND_OF = {"thumb": 3, "index": 5, "pinky": 17}
SIDES = {"L": dict(wrist=15, elbow=13, thumb=21, index=19, pinky=17),
         "R": dict(wrist=16, elbow=14, thumb=22, index=20, pinky=18)}
BODIES = ["MediaPipe", "RTMW-l"]


def hand_box(pts, side):
    s = SIDES[side]
    w, e = pts[IDX[s["wrist"]], :2], pts[IDX[s["elbow"]], :2]
    if not (np.isfinite(w).all() and np.isfinite(e).all()):
        return None
    fore = w - e
    L = max(np.linalg.norm(fore), 30.0)
    c = w + 0.4 * fore  # 손은 손목에서 팔뚝 방향으로 조금 더 나가 있다
    h = 0.55 * L
    return np.array([c[0] - h, c[1] - h, c[0] + h, c[1] + h])


def add_hands(frame, pts, hand_model, times):
    """pts의 손 3점을 손 모델 결과로 바꾼 사본"""
    out = pts.copy()
    for side in "LR":
        bx = hand_box(pts, side)
        if bx is None:
            continue
        t0 = time.time()
        kp, sc = hand_model(frame, bboxes=[bx])
        times.append(time.time() - t0)
        for name, hi in HAND_OF.items():
            out[IDX[SIDES[side][name]]] = [kp[0][hi, 0], kp[0][hi, 1], sc[0][hi]]
    return out


def score_gt(det, poses, hand_model):
    """①과 같은 15프레임, 같은 정답. 손 점(17~22)만."""
    src = Path(r"C:\Users\SSAFY\Downloads\파일들")
    fix = pd.read_csv(ROOT / "pose_fix_input.csv", encoding="utf-8-sig")
    old = pd.read_csv(ROOT / "out" / "pose" / "pose_2d.csv")
    old = old[(old.video == "fail") & (old.pose_idx == 0)]
    frames = sorted(fix["프레임"].unique())
    ts = [float(r[0]) for r in csv.reader(open(src / "fail_timestamps.csv", encoding="utf-8-sig")) if r]
    cap = cv2.VideoCapture(str(src / "20261026_202928.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0] - 5)
    rows, tt = [], []
    for idx in range(frames[0] - 5, frames[-1] + 1):
        ok, frame = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - ts[idx]) > 0.001:
            raise RuntimeError(f"frame {idx}")
        if idx not in frames:
            continue
        o = old[old.frame == idx].set_index("landmark_id")
        mp_pts = np.array([[o.loc[m, "x_px"], o.loc[m, "y_px"], o.loc[m, "visibility"]] for m in
                           [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]])
        hip = o.loc[[23, 24], ["x_px", "y_px"]].to_numpy().mean(axis=0)
        box = pick_box(det(frame), prev_center=hip)
        kp, sc = poses["RTMW-l"](frame, bboxes=[box])
        rtm_pts = wb_to_ours(kp[0], sc[0])
        preds = {"MediaPipe": mp_pts, "RTMW-l": rtm_pts,
                 "MediaPipe+손": add_hands(frame, mp_pts, hand_model, tt),
                 "RTMW-l+손": add_hands(frame, rtm_pts, hand_model, tt)}
        f = fix[fix["프레임"] == idx].set_index("점번호")
        for m in [17, 18, 19, 20, 21, 22]:
            if m in f.index:
                r = f.loc[m]
                if r["상태"] != "고침":
                    continue
                gt, status = np.array([r["고친x"], r["고친y"]], float), "고침"
            else:
                gt, status = o.loc[m, ["x_px", "y_px"]].to_numpy(float), "손 안 댐"
            row = dict(frame=idx, mp_id=m, status=status)
            for k, p in preds.items():
                row[k] = float(np.hypot(*(p[IDX[m], :2] - gt)))
            rows.append(row)
    return pd.DataFrame(rows)


def run_samples(hand_model):
    items = pd.read_csv(OUT / "sample_videos.csv").to_dict("records")
    rows, tt = [], []
    for k, it in enumerate(items, 1):
        npz = OUT / f"sample_{k:02d}.npz"
        if not npz.exists():
            continue
        print(f"[{k}/{len(items)}] hands", flush=True)
        base = np.load(npz)
        step = max(1, round(it["fps"] / 30))
        frames_idx = list(range(int(it["a"]), int(it["b"]) + 1, step))
        combo = {b: [] for b in BODIES}
        cap = cv2.VideoCapture(str(VIDEO_DIR / it["file"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(it["a"]))
        i, j, best = int(it["a"]), 0, (-1, None)
        while i <= int(it["b"]) and j < len(base["MediaPipe"]):
            ok, fr = cap.read()
            if not ok:
                break
            if i in frames_idx:
                cur = {}
                for b in BODIES:
                    cur[b] = add_hands(fr, base[b][j], hand_model, tt)
                    combo[b].append(cur[b])
                ids = [IDX[m] for m in (17, 18, 19, 20, 21, 22)]
                dis = np.nansum(np.linalg.norm(cur["RTMW-l"][ids, :2] - base["RTMW-l"][j][ids, :2], axis=1))
                if dis > best[0]:
                    best = (dis, (fr.copy(), j, i))
                j += 1
            i += 1
        cap.release()
        arrs = {"MediaPipe": base["MediaPipe"], "RTMW-l": base["RTMW-l"],
                "MediaPipe+손": np.array(combo["MediaPipe"]), "RTMW-l+손": np.array(combo["RTMW-l"])}
        np.savez_compressed(OUT / f"hands_{k:02d}.npz", MediaPipe_hand=arrs["MediaPipe+손"], RTMW_hand=arrs["RTMW-l+손"])
        for name, a in arrs.items():
            row = dict(file=it["file"], model=name)
            row.update(metrics(a))
            rows.append(row)
        if best[1] is not None:  # 손을 크게 잘라서 네 가지를 나란히
            fr, jj, fi = best[1]
            panels = []
            for name, a in [("MediaPipe", base["MediaPipe"][jj]), ("RTMW-l", base["RTMW-l"][jj]),
                            ("MediaPipe+hand", np.array(combo["MediaPipe"])[jj]), ("RTMW-l+hand", np.array(combo["RTMW-l"])[jj])]:
                for side in "LR":
                    bx = hand_box(base["RTMW-l"][jj], side)
                    if bx is None:
                        continue
                    x0, y0, x1, y1 = [int(v) for v in bx]
                    pad = int(0.4 * (x1 - x0))
                    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
                    x1, y1 = min(fr.shape[1], x1 + pad), min(fr.shape[0], y1 + pad)
                    im = fr[y0:y1, x0:x1].copy()
                    if im.size == 0:
                        continue
                    s = SIDES[side]
                    for key, col in [("wrist", (255, 255, 255)), ("thumb", (0, 0, 255)), ("index", (0, 255, 0)), ("pinky", (255, 0, 0))]:
                        p = a[IDX[s[key]], :2]
                        if np.isfinite(p).all():
                            cv2.circle(im, (int(p[0] - x0), int(p[1] - y0)), max(3, im.shape[0] // 40), col, -1)
                    im = cv2.resize(im, (240, 240))
                    cv2.putText(im, f"{name} {side}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    cv2.putText(im, f"{name} {side}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                    panels.append(im)
            if panels:
                stem = Path(it["file"]).stem
                rows_img = [np.hstack(panels[r:r + 2]) for r in range(0, len(panels), 2) if len(panels[r:r + 2]) == 2]
                if rows_img:
                    cv2.imencode(".png", np.vstack(rows_img))[1].tofile(str(IMG / f"{stem}_f{fi}.png"))
    return pd.DataFrame(rows), float(np.mean(tt) * 1000) if tt else np.nan


def main():
    det, poses = load_rtm("cuda")
    hand_model = RTMPose(HAND_URL, model_input_size=(256, 256), backend="onnxruntime", device="cuda")
    G = score_gt(det, poses, hand_model)
    G.to_csv(OUT / "hands_gt_points.csv", index=False, encoding="utf-8-sig")
    S, hand_ms = run_samples(hand_model)
    S.to_csv(OUT / "hands_sample_metrics.csv", index=False, encoding="utf-8-sig")
    models = ["MediaPipe", "RTMW-l", "MediaPipe+손", "RTMW-l+손"]
    lines = [f"손 모델(RTMPose-m hand) 손 하나당 평균 {hand_ms / 1:.1f} ms (프레임당 손 2개)", ""]
    for title, df in [("정답 손 점 전체", G), ("MediaPipe가 틀렸던 손 점", G[G.status == "고침"])]:
        lines.append(f"== {title} (n={len(df)})")
        for m in models:
            e = df[m]
            lines.append(f"  {m:13s} 중앙값 {e.median():5.1f}px | 평균 {e.mean():5.1f}px | 10px 안 {(e <= 10).mean()*100:5.1f}% | 20px 안 {(e <= 20).mean()*100:5.1f}%")
        lines.append("")
    lines.append("== 샘플: 손 삼각형 한 프레임 뒤집힘 (1000프레임당, 영상별 평균 / 중앙값)")
    lines.append(S.groupby("model")["hand_flick_per1k"].agg(["mean", "median"]).round(2).reindex(models).to_string())
    (OUT / "hands_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
