"""촬영 원본 → COLMAP 입력 폴더 정리.

- 사진(jpg/heic 제외 jpg·png): EXIF 회전을 실제로 적용해 저장 (COLMAP 은 EXIF 회전을 무시함).
- 영상(mp4/mov): ffmpeg 로 초당 --fps 장 뽑고, 1초 묶음마다 가장 선명한 1장만, 너무 흐린 것(라플라시안 분산 < --min-sharp)은 버림.
  가로로 누운 영상(가로 > 세로)은 기본으로 건너뛴다 (--keep-landscape 로 포함).
사용:
  python prep_images.py --src "1102암장/01. 검정빨강홀드 벽" --photos out/x/images --frames out/x/vimages
"""
import argparse, glob, os, subprocess, shutil, tempfile
import numpy as np
import cv2
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--photos"); ap.add_argument("--frames")
ap.add_argument("--fps", type=float, default=2); ap.add_argument("--min-sharp", type=float, default=12)
ap.add_argument("--keep-landscape", action="store_true"); ap.add_argument("--ffmpeg", default="ffmpeg")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.src, "*")))
if a.photos:
    os.makedirs(a.photos, exist_ok=True); n = 0
    for f in files:
        if os.path.splitext(f)[1].lower() not in (".jpg", ".jpeg", ".png"): continue
        im = Image.open(f); ex = im.getexif(); r = ImageOps.exif_transpose(im); ex[274] = 1
        r.save(os.path.join(a.photos, f"p{n:03d}.jpg"), quality=95, exif=ex.tobytes()); n += 1
    print("photos", n, "->", a.photos)

if a.frames:
    os.makedirs(a.frames, exist_ok=True); kept = 0
    vids = [f for f in files if os.path.splitext(f)[1].lower() in (".mp4", ".mov", ".m4v")]
    for vi, f in enumerate(vids):
        tmp = tempfile.mkdtemp()
        subprocess.run([a.ffmpeg, "-loglevel", "error", "-y", "-i", f, "-vf", f"fps={a.fps}", "-qscale:v", "2",
                        os.path.join(tmp, "%04d.jpg")], check=True)
        fr = sorted(glob.glob(os.path.join(tmp, "*.jpg")))
        if not fr: continue
        h, w = cv2.imread(fr[0]).shape[:2]
        if w > h and not a.keep_landscape: print("skip landscape", os.path.basename(f)); shutil.rmtree(tmp); continue
        sh = [cv2.Laplacian(cv2.imread(x, 0), cv2.CV_64F).var() for x in fr]
        step = max(1, int(round(a.fps)))
        for k in range(0, len(fr), step):
            j = k + int(np.argmax(sh[k:k + step]))
            if sh[j] < a.min_sharp: continue
            shutil.copy(fr[j], os.path.join(a.frames, f"v{vi:02d}_{j:04d}.jpg")); kept += 1
        shutil.rmtree(tmp)
    print("videos", len(vids), "frames kept", kept, "->", a.frames)
