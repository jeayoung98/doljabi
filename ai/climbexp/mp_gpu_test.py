"""Does the MediaPipe pose GPU delegate work here? Times CPU vs GPU on the first 150 frames of one video."""
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model = open("models/pose_landmarker_heavy.task", "rb").read()
cap = cv2.VideoCapture(sys.argv[1])
frames = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB) for _ in range(150)]
for name, d in [("cpu", python.BaseOptions.Delegate.CPU), ("gpu", python.BaseOptions.Delegate.GPU)]:
    try:
        opts = vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_buffer=model, delegate=d),
                                            running_mode=vision.RunningMode.VIDEO, num_poses=1)
        with vision.PoseLandmarker.create_from_options(opts) as lm:
            t = time.time()
            hits = sum(bool(lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=f), i * 33).pose_landmarks)
                       for i, f in enumerate(frames))
            print(name, f"{150 / (time.time() - t):.1f} fps, detected {hits}/150")
    except Exception as e:
        print(name, "FAILED:", type(e).__name__, str(e)[:300])
