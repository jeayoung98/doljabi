"""MediaPipe pose (full model, VIDEO mode) on a video → pose/full/<stem>.npz (same layout as tools/pose/bench.py) and
poseFrames/<stem>.json (post-processed 16 points, tools/pose/post.py). Model loaded as a buffer: MediaPipe cannot open
non-ASCII paths, and this analysis folder has one.
usage: pose_video.py <analysis_dir> <video>... --person P4 --problem G16 [--fps 15] [--long 1920] [--conf 0.3]
"""
import sys, os, time, argparse, json
import numpy as np, cv2
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pose"))
from post import postprocess, to_pose_frames

ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("videos", nargs="+"); ap.add_argument("--person", required=True); ap.add_argument("--problem", required=True)
ap.add_argument("--fps", type=float, default=15); ap.add_argument("--long", type=int, default=1920); ap.add_argument("--conf", type=float, default=0.3); a = ap.parse_args()
A = a.analysis_dir; os.makedirs(os.path.join(A, "pose", "full"), exist_ok=True); os.makedirs(os.path.join(A, "poseFrames"), exist_ok=True)
buf = open(os.path.join(A, "tools", "pose", "models", "pose_landmarker_full.task"), "rb").read()
for p in a.videos:
    stem = os.path.splitext(os.path.basename(p))[0]
    lmk = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_buffer=buf), running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=a.conf, min_pose_presence_confidence=a.conf, min_tracking_confidence=a.conf))
    cap = cv2.VideoCapture(p); src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; step = src_fps / a.fps; nxt = 0.0; i = 0; T, L, MS = [], [], []; hw = (0, 0)
    while True:
        ok, f = cap.read()
        if not ok: break
        if i + 1e-6 >= nxt:
            nxt += step; h, w = f.shape[:2]; s = a.long / max(h, w)
            if s < 1: f = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            hw = f.shape[:2]; img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); t_ms = int(i / src_fps * 1000)
            t0 = time.perf_counter(); r = lmk.detect_for_video(img, t_ms); MS.append((time.perf_counter() - t0) * 1000); T.append(t_ms / 1000)
            L.append([[q.x, q.y, q.visibility, q.presence] for q in r.pose_landmarks[0]] if r.pose_landmarks else np.full((33, 4), np.nan).tolist())
        i += 1
    cap.release(); lmk.close(); t, lm = np.array(T), np.array(L, np.float32)
    np.savez_compressed(os.path.join(A, "pose", "full", stem + ".npz"), t=t, lm=lm, ms=np.array(MS), hw=np.array(hw))
    pp, n_side, n_drop = postprocess(lm, int(a.fps)); pf = to_pose_frames(t, pp, int(a.fps))
    pf.update(model="pose_landmarker_full", frameW=int(hw[1]), frameH=int(hw[0]), postprocessed=True, video=stem, person=a.person, problem=a.problem)
    json.dump(pf, open(os.path.join(A, "poseFrames", stem + ".json"), "w"), separators=(",", ":"))
    print(f"{stem}: frames {len(T)} det {np.mean(np.isfinite(lm[:, 0, 0])):.3f} side_fix {n_side} drop {n_drop} ms_med {np.median(MS):.0f}", flush=True)
