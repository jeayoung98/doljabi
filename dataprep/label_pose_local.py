"""label_pose.py for a PC without torch (no H200): rtmlib's Wholebody (YOLOX-m person detector + the same RTMW-x
384x288 pose model) instead of YOLO11x-pose. Same output format (out/<video_id>.npz, out/viz/*.jpg).
The person is picked by RTMW's own wrists/ankles against the clicked limb points (left/right swap allowed).

Usage: python label_pose_local.py <out dir> <videos dir> [video_id ...]   (skips videos whose npz exists)
"""
import sys, pathlib, urllib.request, numpy as np
import onnxruntime; onnxruntime.preload_dlls()
import cv2
from rtmlib import Wholebody
import label_pose
from label_pose import sheet_rows, labeled_frames, viz, DRIVE, WIN
label_pose.cv2 = cv2                                # label_pose imports cv2 only when run as a script

END = [9, 10, 15, 16]                               # lwrist rwrist lankle rankle = lh rh lf rf


def pick(kps, click_px, prev):
    if not len(kps): return None
    ok = ~np.isnan(click_px[:, 0])
    if ok.any():
        sw = click_px[[1, 0, 3, 2]]
        cost = [min(np.linalg.norm(k[END][ok] - click_px[ok], axis=1).mean(), np.linalg.norm(k[END][ok] - sw[ok], axis=1).mean()) for k in kps]
        return int(np.argmin(cost))
    ctr = kps[:, :17].mean(1)
    return int(np.argmin(np.linalg.norm(ctr - prev, axis=1))) if prev is not None else 0


def run(vid, frames, drive_id, model, OUT, VID):
    (OUT / "viz").mkdir(parents=True, exist_ok=True); VID.mkdir(exist_ok=True)
    src = VID / f"{vid}.mp4"
    if not src.exists():
        part = src.with_suffix(".part"); urllib.request.urlretrieve(DRIVE + drive_id, part); part.rename(src)
    want = {f + d: f for f in frames for d in range(-WIN, WIN + 1)}
    cap = cv2.VideoCapture(str(src)); n_cap = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    kps = {f: [] for f in frames}; mids = {}; prev, i, last = None, 0, max(want)
    while i <= last:
        if i not in want:
            if not cap.grab(): break
            i += 1; continue
        ok, img = cap.read()
        if not ok: break
        h, w = img.shape[:2]; s = min(1.0, 1920 / max(h, w))
        if s < 1: img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]; f = want[i]
        k, sc = model(img)
        j = pick(np.asarray(k), frames[f] * [W, H], prev)
        if j is not None:
            kp = np.c_[k[j], sc[j]]; kps[f].append(kp); prev = kp[:17, :2].mean(0)
        if i == f: mids[f] = img
        i += 1
    cap.release()
    F = sorted(frames); KP = np.zeros((len(F), 133, 3), np.float32); BX = np.zeros((len(F), 4), np.float32)
    for n, f in enumerate(F):
        if kps[f]:
            KP[n] = np.median(kps[f], 0); xy = KP[n][:23, :2]; BX[n] = [*xy.min(0), *xy.max(0)]
            if f in mids: viz(mids[f], KP[n], frames[f] * [W, H], OUT / "viz" / f"{vid}_{f}.jpg")
    np.savez_compressed(OUT / f"{vid}.npz", frame=np.array(F), kp=KP, box=BX, hw=np.array([H, W]),
                        n_ok=np.array([len(kps[f]) for f in F]), n_cap=n_cap)
    print(vid, f"{W}x{H}", "frames", len(F), "found", int(BX.any(1).sum()), "cap_frames", n_cap, "max_frame", F[-1], flush=True)


if __name__ == "__main__":
    OUT, VID = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    fr, drive = labeled_frames(sheet_rows())
    todo = sys.argv[3:] or sorted(fr)
    model = Wholebody(mode="performance", backend="onnxruntime", device="cuda")
    for v in todo:
        if (OUT / f"{v}.npz").exists(): continue
        try:
            run(v, fr[v], drive[v], model, OUT, VID)
        except Exception as e:
            print(v, "FAIL", repr(e), flush=True)
