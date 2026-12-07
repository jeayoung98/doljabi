import re, subprocess, sys, json, pathlib, datetime as dt
import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
vdir = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
out_dir.mkdir(exist_ok=True)
rows = []
for p in sorted(vdir.iterdir()):
    info = subprocess.run([FF, "-i", str(p)], capture_output=True, text=True, errors="ignore").stderr
    ct = re.search(r"creation_time\s*:\s*(\S+)", info)
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    res = re.search(r"Video:.*?, (\d{3,5})x(\d{3,5})", info)
    fps = re.search(r"([\d.]+) fps", info)
    rot = re.search(r"rotation of (-?[\d.]+)", info) or re.search(r"rotate\s*:\s*(-?\d+)", info)
    d = int(dur[1]) * 3600 + int(dur[2]) * 60 + float(dur[3])
    rows.append(dict(name=p.name, ct=ct[1] if ct else None, dur=round(d, 1),
                     res=f"{res[1]}x{res[2]}" if res else None, fps=fps[1] if fps else None,
                     rot=rot[1] if rot else None))
    # contact sheet: 6 frames across the clip
    tiles = []
    for i in range(6):
        t = d * (i + 0.5) / 6
        subprocess.run([FF, "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(p), "-frames:v", "1",
                        "-vf", "scale=-2:360", str(out_dir / f"{p.stem}_{i}.jpg")])
for r in rows:
    print(json.dumps(r))
