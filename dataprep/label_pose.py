"""Skeletons for the team's labeled stances (Google Sheet '전체', status done).

Per done video: download from Drive, read only each row's from_frame / to_frame +-2 frames,
YOLO11x-pose finds the people, keep the one whose wrists/ankles are nearest the clicked limb points
(a_pt at from_frame, b_pt at to_frame), RTMW-x 384x288 on that box, per-joint median over the window.

Writes out/<video_id>.npz:
  frame (F,)        labeled frame numbers (original video frames, same as the sheet)
  kp (F,133,3)      RTMW x px, y px, score (median over the window; zeros = no climber)
  box (F,4), n_ok (F,) frames in the window that found the climber, hw (2,) frame size used
and out/viz/<video_id>_<frame>.jpg (skeleton + clicked points) for eyeballing.

Usage (server, ~/label_pose):  CUDA_VISIBLE_DEVICES=3 ../pose_cmp/venv/bin/python label_pose.py [video_id ...]
"""
import sys, csv, io, pathlib, urllib.request, numpy as np

# tab '전체' (gid 1429034429). Not gviz/tq: its type guessing blanks mixed-type cells.
SHEET = "https://docs.google.com/spreadsheets/d/1DrtEjF5Be4kNSKaUh7mjh9jJn1mb4IGf1TezljixKh0/export?format=csv&gid=1429034429"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="  # gdown fails on many of these files
RTMW = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
YOLO_PT = pathlib.Path.home() / "pose_cmp" / "yolo11x-pose.pt"
WIN = 2                      # +-frames around each labeled frame
END_YOLO = [9, 10, 15, 16]   # COCO lwrist rwrist lankle rankle = lh rh lf rf
OUT, VID = pathlib.Path("out"), pathlib.Path("videos")


def sheet_rows():
    """Done rows of SHEET, then of each sheet in the environment's SHEET_EXTRA (space-separated csv export addresses;
    11/13: the 18 new test v3 videos are labeled in a sheet of their own). A row_id seen twice is an error."""
    import os
    rows = [r for u in [SHEET] + os.environ.get("SHEET_EXTRA", "").split()
            for r in csv.DictReader(io.StringIO(urllib.request.urlopen(u).read().decode("utf-8"))) if r["status"] == "done"]
    assert len({r["row_id"] for r in rows}) == len(rows), "the sheets share a row_id"
    return rows


def parse_pts(s):
    """'x,y|x,y||x,y' -> (4,2) normalized, NaN where blank."""
    p = np.full((4, 2), np.nan)
    for i, t in enumerate(s.split("|")[:4]):
        if "," in t:
            p[i] = [float(v) for v in t.split(",")[:2]]
    return p


def labeled_frames(rows):
    """{video_id: {frame: clicks (4,2) normalized}} and {video_id: drive_id}."""
    fr, drive = {}, {}
    for r in rows:
        v = r["video_id"]; drive[v] = r["drive_id"]; d = fr.setdefault(v, {})
        for f, s in ((r["from_frame"], r["a_pt"]), (r["to_frame"], r["b_pt"])):
            f, p = int(float(f)), parse_pts(s)
            d[f] = np.where(np.isnan(p), d.get(f, p), p)   # keep any click seen for this frame
    return fr, drive


def pick(res, click_px, prev_ctr):
    """Index of the person matching the clicks (left/right swap allowed), else nearest previous, else biggest."""
    if res.boxes is None or not len(res.boxes):
        return None
    box = res.boxes.xyxy.cpu().numpy(); kp = res.keypoints.xy.cpu().numpy()[:, END_YOLO]
    ok = ~np.isnan(click_px[:, 0])
    if ok.any():
        swap = click_px[[1, 0, 3, 2]]
        cost = [min(np.linalg.norm(k[ok] - click_px[ok], axis=1).mean(),
                    np.linalg.norm(k[ok] - swap[ok], axis=1).mean()) for k in kp]
        return int(np.argmin(cost))
    ctr = (box[:, :2] + box[:, 2:]) / 2
    if prev_ctr is not None:
        return int(np.argmin(np.linalg.norm(ctr - prev_ctr, axis=1)))
    return int(np.argmax((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])))


SKEL = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (15, 17), (15, 19), (16, 20), (16, 22), (0, 5), (0, 6)]
COL = [(0, 0, 255), (255, 0, 0), (0, 200, 0), (0, 200, 255)]  # lh red, rh blue, lf green, rf yellow (BGR)


def viz(img, kp, clicks, path):
    im = img.copy()
    for a, b in SKEL:
        if kp[a, 2] > 0 and kp[b, 2] > 0:
            cv2.line(im, tuple(map(int, kp[a, :2])), tuple(map(int, kp[b, :2])), (255, 255, 255), 3)
    for c, p in zip(COL, clicks):
        if not np.isnan(p[0]):
            cv2.circle(im, tuple(map(int, p)), 12, c, 3)
    s = 960 / max(im.shape[:2])
    cv2.imwrite(str(path), cv2.resize(im, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 80])


def run(vid, frames, drive_id, yolo, rtm):
    VID.mkdir(exist_ok=True); (OUT / "viz").mkdir(parents=True, exist_ok=True)
    src = VID / f"{vid}.mp4"
    if not src.exists():
        part = src.with_suffix(".part")
        urllib.request.urlretrieve(DRIVE + drive_id, part)
        part.rename(src)
    want = {f + d: f for f in frames for d in range(-WIN, WIN + 1)}
    cap = cv2.VideoCapture(str(src)); n_cap = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    kps = {f: [] for f in frames}; boxes = {f: [] for f in frames}; mids = {}
    prev, i, last = None, 0, max(want)
    while i <= last:
        if i not in want:
            if not cap.grab(): break
            i += 1; continue
        ok, img = cap.read()
        if not ok: break
        h, w = img.shape[:2]; s = min(1.0, 1920 / max(h, w))
        if s < 1: img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]; f = want[i]
        click_px = frames[f] * [W, H]
        r = yolo.predict(img, imgsz=1280, conf=0.25, verbose=False)[0]
        j = pick(r, click_px, prev)
        if j is not None:
            b = r.boxes.xyxy[j].cpu().numpy(); prev = (b[:2] + b[2:]) / 2
            p, sc = rtm(img, bboxes=[b.tolist()])
            kps[f].append(np.c_[p[0], sc[0]]); boxes[f].append(b)
        if i == f: mids[f] = img
        i += 1
    cap.release()
    F = sorted(frames); KP = np.zeros((len(F), 133, 3), np.float32); BX = np.zeros((len(F), 4), np.float32)
    for k, f in enumerate(F):
        if kps[f]:
            KP[k] = np.median(kps[f], 0); BX[k] = np.median(boxes[f], 0)
            if f in mids: viz(mids[f], KP[k], frames[f] * [W, H], OUT / "viz" / f"{vid}_{f}.jpg")
    np.savez_compressed(OUT / f"{vid}.npz", frame=np.array(F), kp=KP, box=BX, hw=np.array([H, W]),
                        n_ok=np.array([len(kps[f]) for f in F]), n_cap=n_cap)
    print(vid, f"{W}x{H}", "frames", len(F), "found", int((BX.any(1)).sum()), "cap_frames", n_cap, "max_frame", F[-1], flush=True)


if __name__ == "__main__":
    # heavy imports only when extracting, so build_table.py can import the sheet helpers anywhere
    import cv2, onnxruntime; onnxruntime.preload_dlls()
    from ultralytics import YOLO
    from rtmlib import RTMPose
    fr, drive = labeled_frames(sheet_rows())
    todo = sys.argv[1:] or sorted(fr)
    yolo = YOLO(str(YOLO_PT)); rtm = RTMPose(RTMW, model_input_size=(288, 384), backend="onnxruntime", device="cuda")
    for v in todo:
        if (OUT / f"{v}.npz").exists(): continue
        try:
            run(v, fr[v], drive[v], yolo, rtm)
        except Exception as e:
            print(v, "FAIL", repr(e), flush=True)
