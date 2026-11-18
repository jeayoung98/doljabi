"""Clean wall photo per Samsung clip: per-pixel median of frames sampled every 2 s (the climber moves, the wall
doesn't, so the median drops the climber). Writes plates/<clip>.jpg at 540x960, same framing as pose2d."""
import sys, json, subprocess, pathlib, numpy as np, cv2, imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 540, 960
vdir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(exist_ok=True)
for g in json.load(open(sys.argv[3])):
    s = g["samsung"]
    raw = subprocess.run([FF, "-loglevel", "error", "-i", str(vdir / f"{s}.mp4"), "-vf", f"fps=0.5,scale={W}:{H}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    cv2.imwrite(str(out / f"{s}.jpg"), np.median(frames, 0).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(s, len(frames), "frames", flush=True)
