"""02.b벽: 촬영 원본 전부를 COLMAP 입력 하나로 모은다 (기기·종류별 하위 폴더 = 카메라 하나씩).
  gal_photo/  갤럭시 사진 30장 (이미 EXIF 회전 적용된 images/p*.jpg)
  gal_vid/    갤럭시 mp4 2개 프레임
  ip4k/       iPhone 4K 영상 프레임 (기존 vimages 119장, 이름 그대로 → 기존 모델과 대응 가능)
  ipclose/    iPhone 1080p 홀드 근접 영상 IMG_7092~7099 프레임 (처음에 안 쓴 것)
  heic/       iPhone HEIC 사진 7장
영상은 초당 --fps 장 뽑아 그중 선명한 것만(0.5초마다 1장) 남긴다.
"""
import glob, os, shutil, subprocess, tempfile, sys
import numpy as np, cv2

R = "1102암장/02.b벽 (민트-주황색 홀드 문제)/"; W = "out/mesh3d/b_mintorange_1102/"; O = W + "all_images/"
FPS, KEEP_PER_S = 4, 2


def frames(vid, dst, tag):
    tmp = tempfile.mkdtemp()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", vid, "-vf", f"fps={FPS}", "-qscale:v", "2", tmp + "/%04d.jpg"],
                   check=True, stdin=subprocess.DEVNULL)
    fr = sorted(glob.glob(tmp + "/*.jpg")); sh = [cv2.Laplacian(cv2.imread(x, 0), cv2.CV_64F).var() for x in fr]
    step = FPS // KEEP_PER_S; med = np.median(sh); n = 0
    for k in range(0, len(fr), step):
        j = k + int(np.argmax(sh[k:k + step]))
        if sh[j] < 0.5 * med: continue                          # 이 영상 안에서 유독 흐린 장면은 버림
        shutil.copy(fr[j], f"{dst}/{tag}_{j:04d}.jpg"); n += 1
    shutil.rmtree(tmp); return n


for d in ["gal_photo", "gal_vid", "ip4k", "ipclose", "heic"]: os.makedirs(O + d, exist_ok=True)
for f in sorted(glob.glob(W + "images/p*.jpg")): shutil.copy(f, O + "gal_photo/")
for f in sorted(glob.glob(W + "vimages/*.jpg")): shutil.copy(f, O + "ip4k/")
for f in sorted(glob.glob(R + "*.HEIC")):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f, "-q:v", "2", O + "heic/" + os.path.basename(f)[:-5] + ".jpg"],
                   check=True, stdin=subprocess.DEVNULL)
for f in sorted(glob.glob(R + "*.mp4")): print(os.path.basename(f), frames(f, O + "gal_vid", "g" + os.path.basename(f)[-8:-4]), flush=True)
for f in sorted(glob.glob(R + "IMG_70*.MOV")): print(os.path.basename(f), frames(f, O + "ipclose", "c" + os.path.basename(f)[4:8]), flush=True)
for d in sorted(os.listdir(O)): print(d, len(os.listdir(O + d)))
