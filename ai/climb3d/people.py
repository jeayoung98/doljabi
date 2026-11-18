"""Contact sheet of the tracked climber per pair (Samsung + iPhone crop), so a person can name who climbed."""
import sys, json, subprocess, pathlib, numpy as np, cv2, imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1080, 1920
vdir, pose = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
DUR = {pathlib.Path(r["name"]).stem: r["dur"] for r in map(json.loads, open("meta.jsonl"))}


def crop(clip, ext):
    d = np.load(pose / f"{clip}.npz")
    fr, tid, box = d["frame"], d["tid"], d["box"]
    ids, cnt = np.unique(tid[tid >= 0], return_counts=True)
    rise = [np.ptp(np.percentile(box[tid == k, 1], [5, 95])) if c > 30 else 0 for k, c in zip(ids, cnt)]
    m = np.where(tid == ids[np.argmax(rise)])[0]
    j = m[len(m) // 3]  # early-ish: climber low on the wall, closer and larger
    t = fr[j] / (int(d["n_frames"]) / DUR[clip])
    raw = subprocess.run([FF, "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(vdir / f"{clip}.{ext}"), "-frames:v", "1",
                          "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    img = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
    x0, y0, x1, y1 = box[j]
    pad = 0.25 * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = [int(v) for v in (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))]
    c = img[y0:y1, x0:x1]
    s = 360 / c.shape[0]
    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), 360))
    out = np.zeros((360, 240, 3), np.uint8)
    w = min(240, c.shape[1]); out[:, (240 - w) // 2:(240 - w) // 2 + w] = c[:, (c.shape[1] - w) // 2:(c.shape[1] - w) // 2 + w]
    return out


tiles = []
for k, g in enumerate(json.load(open("groups.json")), 1):
    t = np.hstack([crop(g["samsung"], "mp4"), crop(g["iphone"], "MOV")])
    bar = np.full((40, 480, 3), 255, np.uint8)
    cv2.putText(bar, f"#{k} {g['wall']} {g['samsung'][9:]}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    tiles.append(np.vstack([bar, t]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(sys.argv[3], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(len(tiles), "tiles")
