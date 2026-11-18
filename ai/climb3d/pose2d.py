"""YOLO pose tracking on every frame, both cameras normalized to 1080x1920 portrait.
out/<clip>.npz: frame idx, track id, box xyxy, kpts (17,3) per detection."""
import sys, subprocess, json, pathlib, numpy as np, imageio_ffmpeg
from ultralytics import YOLO

FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1080, 1920
vdir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(exist_ok=True)
model = YOLO("yolo11x-pose.pt")

clips = []
for g in json.load(open(sys.argv[3])):
    clips += [vdir / f"{g['samsung']}.mp4", vdir / f"{g['iphone']}.MOV"]

for p in clips:
    dst = out / f"{p.stem}.npz"
    if dst.exists():
        continue
    proc = subprocess.Popen([FF, "-loglevel", "error", "-i", str(p), "-vf", f"scale={W}:{H}",
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    model.predictor = None  # fresh tracker per clip
    fr, tid, box, kp = [], [], [], []
    i = 0
    while True:
        raw = proc.stdout.read(W * H * 3)
        if len(raw) < W * H * 3:
            break
        img = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
        r = model.track(img, persist=True, imgsz=1280, conf=0.25, verbose=False, half=True)[0]
        if r.boxes is not None and len(r.boxes):
            ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else -np.ones(len(r.boxes), int)
            k = np.concatenate([r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()[..., None]], -1)
            for j in range(len(r.boxes)):
                fr.append(i); tid.append(ids[j]); box.append(r.boxes.xyxy[j].cpu().numpy()); kp.append(k[j])
        i += 1
    np.savez(dst, frame=np.array(fr), tid=np.array(tid), box=np.array(box).reshape(-1, 4),
             kpts=np.array(kp).reshape(-1, 17, 3), n_frames=i)
    print(p.name, i, "frames", len(fr), "dets", flush=True)
