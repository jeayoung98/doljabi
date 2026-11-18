"""Audio cross-correlation offset between paired clips. offset>0: iPhone starts later than Samsung by offset sec."""
import sys, subprocess, json, pathlib, numpy as np, imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
SR = 4000
vdir = pathlib.Path(sys.argv[1])

def audio(p):
    raw = subprocess.run([FF, "-loglevel", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)

PAIRS = [l.split() for l in open(sys.argv[2]) if l.strip()]
for s, i in PAIRS:
    a, b = audio(vdir / f"{s}.mp4"), audio(vdir / f"{i}.MOV")
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    k = int(np.argmax(c)); lag = k if k < n // 2 else k - n
    peak = c[k] / np.sqrt((a @ a) * (b @ b))
    # lag>0: a's event at t corresponds to b at t-lag -> b started later
    print(json.dumps(dict(samsung=s, iphone=i, offset=round(lag / SR, 3), corr=round(float(peak), 3))))
