"""c·d·e벽: 서버에 받아 둔 원본(raw/<벽>/)을 COLMAP 입력으로 바꾼다. 기기·해상도별 하위 폴더 = 카메라 하나씩.
  p_<기종>_<가로x세로>/   사진 (HEIC·JPG → JPG, EXIF 회전 적용)
  v_<번호 앞 두 자리>_<가로x세로>/   영상 프레임 (초당 FPS 장 뽑아 그중 선명한 것만 초당 KEEP 장)
사용 (서버 ~/hold3d/cde 에서): python prep_cde.py c d e
"""
import glob, os, re, shutil, subprocess, sys, tempfile
from multiprocessing import Pool
import numpy as np, cv2, imageio_ffmpeg, pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()
FF = imageio_ffmpeg.get_ffmpeg_exe(); FPS, KEEP = 4, 2


def photo(a):
    f, root = a
    im = Image.open(f); model = re.sub(r"[^A-Za-z0-9]", "", str(im.getexif().get(272, "cam"))) or "cam"
    im = ImageOps.exif_transpose(im).convert("RGB"); d = "%s/p_%s_%dx%d" % (root, model, im.width, im.height); os.makedirs(d, exist_ok=True)
    im.save(d + "/" + os.path.splitext(os.path.basename(f))[0] + ".jpg", quality=95, exif=im.getexif()); return os.path.basename(d), 1


def video(a):
    f, root = a
    num = re.sub(r"\D", "", os.path.basename(f))[:4]; tmp = tempfile.mkdtemp()
    subprocess.run([FF, "-loglevel", "error", "-y", "-i", f, "-vf", "fps=%d" % FPS, "-qscale:v", "2", tmp + "/%04d.jpg"], check=True, stdin=subprocess.DEVNULL)
    fr = sorted(glob.glob(tmp + "/*.jpg"))
    if not fr: return "실패 " + os.path.basename(f), 0
    sh = [cv2.Laplacian(cv2.imread(x, 0), cv2.CV_64F).var() for x in fr]; h, w = cv2.imread(fr[0], 0).shape
    d = "%s/v_%s_%dx%d" % (root, num[:2], w, h); os.makedirs(d, exist_ok=True); step = FPS // KEEP; med = np.median(sh); n = 0
    for k in range(0, len(fr), step):
        j = k + int(np.argmax(sh[k:k + step]))
        if sh[j] < 0.5 * med: continue                          # 이 영상 안에서 유독 흐린 장면은 버림
        shutil.copy(fr[j], "%s/%s_%04d.jpg" % (d, num, j)); n += 1
    shutil.rmtree(tmp); print("  %s %.1f초 %dx%d → %d장" % (os.path.basename(f), len(fr) / FPS, w, h, n), flush=True); return os.path.basename(d), n


if __name__ == "__main__":
    for wall in sys.argv[1:]:
        root = wall + "/images"; shutil.rmtree(root, ignore_errors=True); os.makedirs(root)
        fs = sorted(glob.glob("raw/%s/*" % wall)); ph = [f for f in fs if f.lower().endswith((".heic", ".jpg", ".jpeg", ".png"))]; vd = [f for f in fs if f.lower().endswith((".mov", ".mp4"))]
        print("== %s벽: 사진 %d, 영상 %d" % (wall, len(ph), len(vd)), flush=True); cnt = {}
        with Pool(16) as p:
            for k, n in p.map(photo, [(f, root) for f in ph]) + p.map(video, [(f, root) for f in vd]): cnt[k] = cnt.get(k, 0) + n
        for k in sorted(cnt): print("  %-28s %d장" % (k, cnt[k]))
        print("  합계 %d장" % sum(cnt.values()), flush=True)
