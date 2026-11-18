"""Review sheets for the stance corpus: one picture per stance (the video frame at the middle of the stance, cropped to the
climber) with the four limb points and the holds the corpus assigned to them, plus every route hold's id so a reviewer can
name the right one.
usage: review_sheets.py <analysis_dir> [--videos IMG_0484,IMG_0485] [--limit N] [--min-known K]
reads  stance/corpus_stances.csv, <analysis_dir>/../IMG_*.MOV, poseFrames/<stem>.json, contacts/<stem>.json (M), holdmaps/<G>.json
writes stance/review/img/<no>.jpg and stance/review/stances_review.csv

How to review: open stances_review.csv next to the images. For each limb put y (assignment right) or n (wrong) in <limb>_ok;
when n, put the right hold in <limb>_fix (H42 or G01-H42), or - when the limb is not on any hold. Leave _ok blank = not reviewed.
Answers already in the csv are kept when the sheets are regenerated. stance_corpus.py applies them (reviewed / verified columns).
"""
import sys, os, csv, json, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stance_corpus import LIMB_PT, LIMBS, VIS, wall_to_video, video_path

WORK_W = 1080                                   # working frame width (video is 2160 wide)
COLOR = {"LH": (0, 0, 255), "RH": (0, 140, 255), "LF": (255, 100, 0), "RF": (255, 220, 0)}   # BGR
OK_COLS = [l + "_ok" for l in LIMBS]; FIX_COLS = [l + "_fix" for l in LIMBS]
FIELDS = ["no", "video", "problem", "person", "t0", "t1", "known"] + LIMBS + OK_COLS + FIX_COLS + ["note"]
imread = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
imwrite = lambda p, im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--videos"); ap.add_argument("--limit", type=int); ap.add_argument("--min-known", type=int, default=0)
    a = ap.parse_args(); A = a.analysis_dir; out = os.path.join(A, "stance", "review"); os.makedirs(os.path.join(out, "img"), exist_ok=True)
    st = list(csv.DictReader(open(os.path.join(A, "stance", "corpus_stances.csv"), encoding="utf-8-sig")))
    if a.videos: st = [r for r in st if r["video"] in a.videos.split(",")]
    st = [r for r in st if int(r["known"]) >= a.min_known]
    st.sort(key=lambda r: (-int(r["known"]), r["video"], float(r["t0"])))       # most complete stances first
    if a.limit: st = st[: a.limit]
    csv_path = os.path.join(out, "stances_review.csv"); old = {}
    if os.path.exists(csv_path):                                                  # keep the reviewer's answers
        for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")): old[(r["video"], round(float(r["t0"]), 1))] = r
    rows, cache = [], {}
    for no, r in enumerate(st, 1):
        stem, g = r["video"], r["problem"]
        if stem not in cache:
            cap = cv2.VideoCapture(video_path(A, stem)); pf = json.load(open(os.path.join(A, "poseFrames", stem + ".json"), encoding="utf-8"))
            ct = json.load(open(os.path.join(A, "contacts", stem + ".json"), encoding="utf-8")); hm = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8"))
            W, H = hm["frameW"], hm["frameH"]; w2v = wall_to_video(ct, hm, WORK_W)   # wall px → working-frame px (affine or homography)
            polys = {h["id"]: w2v(np.array(h["polygon"], float) * [W, H]) for h in hm["holds"] if h.get("polygon")}
            route = [h["id"] for h in hm["holds"] if (h.get("is_route") or h.get("kind") == "volume") and h["id"] in polys]
            t = np.array([f["t"] for f in pf["frames"]])
            raw = np.array([[p if p is not None else [np.nan] * 3 for p in f["points"]] if f["points"] else [[np.nan] * 3] * 16 for f in pf["frames"]], float)
            cache[stem] = (cap, t, raw, polys, route)
        cap, t, raw, polys, route = cache[stem]
        t0, t1 = float(r["t0"]), float(r["t1"]); tm = (t0 + t1) / 2
        cap.set(cv2.CAP_PROP_POS_MSEC, tm * 1000); ok, fr = cap.read()
        if not ok: print("frame read failed", stem, tm); continue
        fr = cv2.resize(fr, (WORK_W, int(fr.shape[0] * WORK_W / fr.shape[1]))); FW, FH = fr.shape[1], fr.shape[0]
        i = int(np.argmin(np.abs(t - tm))); P = raw[i, :, :2] * [FW, FH]; P[raw[i, :, 2] < VIS] = np.nan
        pts = {l: fn(P[None])[0] for l, fn in LIMB_PT.items()}
        assigned = {l: r[l] for l in LIMBS if r[l]}
        # crop around the climber and the assigned holds
        xy = [p for p in P if np.isfinite(p).all()] + [q for h in assigned.values() for q in polys.get(h, [])]
        xy = np.array(xy) if xy else np.array([[FW / 2, FH / 2]])
        x0, y0 = xy.min(0); x1, y1 = xy.max(0); mx, my = 0.2 * (x1 - x0) + 60, 0.15 * (y1 - y0) + 60
        x0, y0, x1, y1 = int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(FW, x1 + mx)), int(min(FH, y1 + my))
        img = fr.copy()
        for hid in route:                                                          # every route hold with its id (thin, light)
            pp = polys[hid].astype(np.int32); cv2.polylines(img, [pp], True, (200, 200, 200), 1)
            cv2.putText(img, hid.split("-")[-1], tuple(pp.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        for l, hid in assigned.items():                                            # the corpus assignment: outline only, label outside the hold
            if hid in polys:
                pp = polys[hid].astype(np.int32); cv2.polylines(img, [pp], True, COLOR[l], 2)
                cv2.putText(img, f"{l}:{hid.split('-')[-1]}", (pp[:, 0].min(), pp[:, 1].min() - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR[l], 2, cv2.LINE_AA)
        for l, p in pts.items():                                                   # limb points: small ring, hand stays visible
            if np.isfinite(p).all():
                c = tuple(int(v) for v in p); cv2.circle(img, c, 7, COLOR[l], 2)
                if l not in assigned: cv2.putText(img, f"{l}?", (c[0] + 10, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        def finish(im):
            crop = im[y0:y1, x0:x1]; s = 900 / max(1, crop.shape[0]); crop = cv2.resize(crop, None, fx=s, fy=s) if s < 1 or s > 1.6 else crop
            if crop.shape[1] < 760: crop = cv2.copyMakeBorder(crop, 0, 0, 0, 760 - crop.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))   # room for the header line
            head = np.full((44, crop.shape[1], 3), 30, np.uint8)
            cv2.putText(head, f"#{no:04d} {stem} {g} {r['person']}  t {t0:.2f}-{t1:.2f}s  known {r['known']}   " + "  ".join(f"{l}={r[l].split('-')[-1] if r[l] else '?'}" for l in LIMBS),
                        (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            return np.vstack([head, crop])
        imwrite(os.path.join(out, "img", f"{no:04d}.jpg"), finish(img)); imwrite(os.path.join(out, "img", f"{no:04d}_raw.jpg"), finish(fr))   # _raw: same crop, nothing drawn
        rows.append({**{c: "" for c in FIELDS}, "no": f"{no:04d}", "video": stem, "problem": g, "person": r["person"], "t0": r["t0"], "t1": r["t1"], "known": r["known"], **{l: r[l] for l in LIMBS}})
        if no % 50 == 0: print(no, "/", len(st))
    if os.path.exists(csv_path):                                                  # re-read right before writing: answers given while this ran are kept too
        old = {(r["video"], round(float(r["t0"]), 1)): r for r in csv.DictReader(open(csv_path, encoding="utf-8-sig"))}
    for row in rows:
        prev = old.get((row["video"], round(float(row["t0"]), 1)), {}); row.update({c: prev.get(c, "") for c in OK_COLS + FIX_COLS + ["note"]})
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print(f"sheets {len(rows)} → {out}  (answers kept from before: {sum(1 for r in rows if any(r[c] for c in OK_COLS))})")


if __name__ == "__main__": main()
