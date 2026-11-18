"""Register a problem that comes as a wall PHOTO + COCO hold labels + the hold-model result (pull8/push8), plus phone videos
shot from an oblique angle. Produces everything the corpus / evaluation tools expect for an old-style problem:
  inventory/groups/<G>_wall.jpg      photo resized to the wall frame (frameW × frameH)
  holdmaps/<G>.json                  polygons normalised to the wall frame, kind/type, is_route, scale cm_per_px = a + b·y fitted
                                     from the climber's torso (0.337 × height) seen through each video's homography
  holds/<G>_coeffs.json              per hold: type + pull8/push8 in the engine's 8 directions (0 = right, 90 = up, force ON THE BODY)
  contacts/<stem>.json               H (video px → wall px), video_size, limb–hold contact intervals (same rule as tools/holds/route.py)
  inventory/{inventory,problems,climbers}.csv  rows appended when missing
Pose must exist already: pose_video.py writes poseFrames/<stem>.json.
usage: new_problem.py <analysis_dir> --problem G16 --person P4 --photo <jpg> --labels <coco.json> --result <result.json>
                      --videos 20261026_202928,20261026_203114 --height 174 --wingspan 182 --weight 82 [--wall-w 2000]
Direction remap: the hold model writes 8 keys D DL L UL U UR R DR = 0,45,…,315° in SCREEN terms (0 = down, 90 = left) for the force
the LIMB puts on the HOLD. The engine wants the force the hold gives the BODY, 0 = right, 90 = up: engine_deg = (90 − model_deg) mod 360.
"""
import sys, os, csv, json, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from stance_corpus import video_path

imread = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
imwrite = lambda p, im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(p)
MODEL_KEYS = ["D", "DL", "L", "UL", "U", "UR", "R", "DR"]          # model_deg = 45 × index
NEAR, STILL, MIN_S = 0.15, 0.6, 0.3                                  # tools/holds/route.py contact rule
J = {n: i for i, n in enumerate(["L_SHOULDER", "R_SHOULDER", "L_ELBOW", "R_ELBOW", "L_WRIST", "R_WRIST", "L_HIP", "R_HIP", "L_KNEE", "R_KNEE", "L_ANKLE", "R_ANKLE", "L_HEEL", "R_HEEL", "L_TOE", "R_TOE"])}
LIMBS = {"LH": ("L_WRIST", "L_ELBOW"), "RH": ("R_WRIST", "R_ELBOW"), "LF": ("L_TOE", "L_HEEL"), "RF": ("R_TOE", "R_HEEL")}


def remap8(d):
    """model dict (8 keys) → list of 8 values at engine directions 0,45,…,315"""
    return [round(float(d[MODEL_KEYS[int(((90 - k) % 360) / 45)]]), 3) for k in range(0, 360, 45)]


def used_edges(res_hold, pw, ph):
    """the hold model's marked grip edges → [{kind: hook|friction, polygon: [[nx, ny], [nx, ny]]}] normalised like the outline.
    hook (걸림면) = fingers wrap it, you hang/pull from the far side; friction (마찰면) = palm or foot presses it from the normal side"""
    K = {"걸림면": "hook", "마찰면": "friction"}
    return [dict(kind=K.get(e.get("kind"), "friction"), polygon=[[round(float(x) / pw, 4), round(float(y) / ph, 4)] for x, y in e["image"]]) for e in res_hold.get("used_edges", [])]


def homography(frame, wall):
    """video frame → wall image (SIFT + RANSAC); returns H, inliers"""
    sift = cv2.SIFT_create(6000); g1, g2 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.cvtColor(wall, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g1, None); k2, d2 = sift.detectAndCompute(g2, None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    src = np.float32([k1[m.queryIdx].pt for m in good]); dst = np.float32([k2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return H, int(mask.sum())


def load_pose(A, stem):
    pf = json.load(open(os.path.join(A, "poseFrames", stem + ".json"), encoding="utf-8"))
    raw = np.array([[p if p is not None else [np.nan] * 3 for p in f["points"]] if f["points"] else [[np.nan] * 3] * 16 for f in pf["frames"]], float)
    P = raw[..., :2] * [pf["frameW"], pf["frameH"]]; P[raw[..., 2] < 0.3] = np.nan
    return np.array([f["t"] for f in pf["frames"]]), P, pf


def warp(P, H):
    out = np.full(P.shape, np.nan); ok = np.isfinite(P).all(-1)
    if ok.any(): out[ok] = cv2.perspectiveTransform(P[ok].reshape(-1, 1, 2), H).reshape(-1, 2)
    return out


def contacts(track, tl, t, polys, fps):
    n = len(t); on = np.full(n, -1); v = np.r_[np.nan, np.linalg.norm(np.diff(track, axis=0), axis=1) * fps / tl]
    for i in range(n):
        x, y = track[i]
        if not (np.isfinite(x) and (not np.isfinite(v[i]) or v[i] < STILL)): continue
        d = [cv2.pointPolygonTest(p, (float(x), float(y)), True) for p in polys]; k = int(np.argmax(d))
        if d[k] >= -NEAR * tl: on[i] = k
    out, i = [], 0
    while i < n:
        j = i
        while j < n and on[j] == on[i]: j += 1
        if on[i] >= 0 and (j - i) / fps >= MIN_S: out.append((int(on[i]), float(t[i]), float(t[j - 1])))
        i = j
    return out


def append_row(path, key, row):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig"))); fields = list(rows[0]) if rows else list(row)
    if any(list(r.values())[0] == key for r in rows): return False
    with open(path, "a", newline="", encoding="utf-8") as f: csv.DictWriter(f, fieldnames=fields).writerow({**{c: "" for c in fields}, **{k: v for k, v in row.items() if k in fields}})   # plain utf-8: appending with utf-8-sig would insert a BOM mid-file
    return True


def main():
    ap = argparse.ArgumentParser()
    for k in ("analysis_dir",): ap.add_argument(k)
    for k in ("problem", "person", "photo", "labels", "result", "videos"): ap.add_argument("--" + k, required=True)
    for k in ("height", "wingspan", "weight"): ap.add_argument("--" + k, type=float, required=True)
    ap.add_argument("--wall-w", type=int, default=2000); ap.add_argument("--color", default="purple"); a = ap.parse_args()
    A, g, stems = a.analysis_dir, a.problem, a.videos.split(",")
    for d in ("holdmaps", "holds", "contacts", os.path.join("inventory", "groups")): os.makedirs(os.path.join(A, d), exist_ok=True)
    # ---- wall image
    photo = imread(a.photo); k = a.wall_w / photo.shape[1]; wall = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); W, H = wall.shape[1], wall.shape[0]
    imwrite(os.path.join(A, "inventory", "groups", g + "_wall.jpg"), wall)
    # ---- labels + hold model result
    L = json.load(open(a.labels, encoding="utf-8")); R = json.load(open(a.result, encoding="utf-8"))
    pw, ph = L["images"][0]["width"], L["images"][0]["height"]; excluded = {int(x["id"]) if isinstance(x, dict) else int(x) for x in R.get("excluded", [])}
    res = {int(h["id"]): h for h in R["holds"]}
    holds, coeffs = [], {}
    for an in sorted(L["annotations"], key=lambda x: x["id"]):
        hid = f"{g}-H{an['id']:02d}"; typ = an["attributes"].get("hold_type", "unknown"); seg = np.array(an["segmentation"][0], float).reshape(-1, 2) / [pw, ph]
        bx = an["bbox"]; route = an["id"] not in excluded and an["id"] in res
        holds.append(dict(id=hid, kind="volume" if typ == "volume" else "hold", type=typ, color=a.color if route else None, conf=1.0, outline=True,
                          bbox=[round(bx[0] / pw, 4), round(bx[1] / ph, 4), round((bx[0] + bx[2]) / pw, 4), round((bx[1] + bx[3]) / ph, 4)],
                          polygon=[[round(float(x), 4), round(float(y), 4)] for x, y in seg], standable=None, touches={}, is_route=route,
                          used_edges=used_edges(res[an["id"]], pw, ph) if route else []))
        if route: coeffs[hid] = dict(type=typ, pull8=remap8(res[an["id"]]["pull8"]), push8=remap8(res[an["id"]]["push8"]), source="hold model pull8/push8 (" + R.get("method", "") + ")")
    print(f"[holds] {len(holds)} labelled, route {sum(h['is_route'] for h in holds)}, excluded {sorted(excluded)}, types {sorted(set(h['type'] for h in holds))}")
    # ---- per video: homography, scale samples, contacts
    polys_px = [(np.array(h["polygon"], float) * [W, H]).astype(np.float32) for h in holds]; route_idx = [i for i, h in enumerate(holds) if h["is_route"] or h["kind"] == "volume"]
    torso_cm = S.RATIO["torso"] * a.height; samples = []; per_video = {}
    for stem in stems:
        cap = cv2.VideoCapture(video_path(A, stem)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps_v = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000); ok, fr = cap.read(); cap.release()
        t, P, pf = load_pose(A, stem); fr = cv2.resize(fr, (pf["frameW"], pf["frameH"]))
        Hm, inl = homography(fr, wall); Pw = warp(P.reshape(-1, 2), Hm).reshape(P.shape)
        sh, hp = (Pw[:, 0] + Pw[:, 1]) / 2, (Pw[:, 6] + Pw[:, 7]) / 2; tpx = np.linalg.norm(sh - hp, axis=1); ymid = (sh[:, 1] + hp[:, 1]) / 2
        okf = np.isfinite(tpx) & (tpx > 0); samples += list(zip(ymid[okf], torso_cm / tpx[okf]))
        per_video[stem] = dict(H=Hm, inliers=inl, t=t, Pw=Pw, tl=float(np.nanmedian(tpx)), fps=pf["fps"], sec=n / fps_v, size=(pf["frameW"], pf["frameH"]), src_fps=fps_v)
        print(f"[{stem}] homography inliers {inl} | torso px median {np.nanmedian(tpx):.0f} | frames {len(t)}")
    # ---- scale: cm_per_px = a + b·y, least squares on band medians (robust to a few leaning frames)
    ys, cs = np.array(samples).T; keep = np.abs(cs / np.median(cs) - 1) < 0.35; ys, cs = ys[keep], cs[keep]
    bands = np.quantile(ys, np.linspace(0, 1, 5)); by, bc = [], []
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = (ys >= lo) & (ys <= hi)
        if m.sum() >= 5: by.append(np.median(ys[m])); bc.append(np.median(cs[m]))
    b, a0 = np.polyfit(by, bc, 1) if len(by) >= 2 else (0.0, float(np.median(cs))); y_ref = float(np.median(ys))
    scale = dict(model="cm_per_px = a + b*y (group-wall px, y down)", a=round(float(a0), 5), b=round(float(b), 7), y_ref=round(y_ref, 1), cm_per_px_at_ref=round(float(a0 + b * y_ref), 4),
                 bands=len(by), n=int(keep.sum()), person_at_ref={a.person: round(float(a0 + b * y_ref), 4)}, segment_at_ref={"torso": round(float(a0 + b * y_ref), 4)},
                 ratios=f"torso = {S.RATIO['torso']} × height {a.height:.0f} cm (height is an ESTIMATE until measured)", fit_segments=["torso"], source="new_problem.py: torso through video homography")
    print(f"[scale] cm/px at y_ref {y_ref:.0f}: {scale['cm_per_px_at_ref']}  (a {a0:.4f}, b {b:.2e}, n {keep.sum()}) → wall {W * scale['cm_per_px_at_ref']:.0f} × {H * scale['cm_per_px_at_ref']:.0f} cm")
    hm = dict(problem=g, frameW=W, frameH=H, space="image_normalized", model="human COCO labels (" + os.path.basename(a.labels) + ")", route_color=a.color, route_color_source="user", scale=scale, holds=holds)
    json.dump(hm, open(os.path.join(A, "holdmaps", g + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"_doc": "pull8/push8: capacity (× body weight, 0..1) of the force the hold gives the body at engine directions 0,45,…,315° (0 right, 90 up); "
                       "pull = limb hooks the hold, push = limb presses it. Converted from the hold model (screen D/DL/…, force on the hold). Falls back to default_by_type when absent.",
               "default_by_type": S.DEFAULT_BY_TYPE, "holds": coeffs}, open(os.path.join(A, "holds", g + "_coeffs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # ---- contacts
    for stem, v in per_video.items():
        tr = {}
        for limb, (p, q) in LIMBS.items():
            pa, pb = v["Pw"][:, J[p]], v["Pw"][:, J[q]]; tr[limb] = pa + 0.35 * (pa - pb) if limb[1] == "H" else (pa + pb) / 2
        iv = [dict(limb=l, hold=holds[route_idx[k]]["id"], t0=round(t0, 2), t1=round(t1, 2)) for l in LIMBS for k, t0, t1 in contacts(tr[l], v["tl"], v["t"], [polys_px[i] for i in route_idx], v["fps"])]
        json.dump(dict(video=stem, problem=g, align_inliers=v["inliers"], aligned=True, H=v["H"].tolist(), video_size=list(v["size"]), intervals=iv),
                  open(os.path.join(A, "contacts", stem + ".json"), "w", encoding="utf-8"), indent=1)
        print(f"[{stem}] contacts {len(iv)}: " + ", ".join(f"{l}×{sum(1 for x in iv if x['limb'] == l)}" for l in LIMBS))
        # alignment check picture: route holds drawn on the video frame
        cap = cv2.VideoCapture(video_path(A, stem)); cap.set(cv2.CAP_PROP_POS_MSEC, 1000); ok, fr = cap.read(); cap.release(); fr = cv2.resize(fr, v["size"]); Hi = np.linalg.inv(v["H"])
        for i in route_idx:
            pp = cv2.perspectiveTransform(polys_px[i].reshape(-1, 1, 2), Hi).reshape(-1, 2).astype(np.int32); cv2.polylines(fr, [pp], True, (255, 0, 255), 2)
            cv2.putText(fr, holds[i]["id"].split("-")[-1], tuple(pp.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        imwrite(os.path.join(A, "contacts", stem + "_align.jpg"), fr)
    # ---- inventory rows
    fps0 = next(iter(per_video.values()))["src_fps"]
    print("[inventory] problems +", append_row(os.path.join(A, "inventory", "problems.csv"), g, {"문제": g, "영상들": " ".join(stems), "시도수": len(stems), "빈벽이미지": f"groups/{g}_wall.jpg", "루트색": a.color, "비고": "10/26 사진+COCO 라벨+홀드모델 계수"}),
          "| climbers +", append_row(os.path.join(A, "inventory", "climbers.csv"), a.person, {"사람": a.person, "옷(촬영일)": "10/26", "키(cm)": a.height, "윙스팬(cm)": a.wingspan, "몸무게(kg)": a.weight, "영상": " ".join(stems), "악력(선택)": "", "비고": ""} | {"이름": "(추정값 — 실측 전)"}))
    for stem, v in per_video.items():
        print("[inventory] video +", stem, append_row(os.path.join(A, "inventory", "inventory.csv"), stem, {"영상": stem, "문제(자동)": g, "사람(추정)": a.person, "사람(확정)": a.person, "길이(초)": round(v["sec"], 1),
              "해상도": f"{v['size'][0]}x{v['size'][1]}", "fps": round(v["src_fps"], 2), "미검출(%)": int(round(100 * np.mean(~np.isfinite(v["Pw"][:, 0, 0])))), "비고": "10/26 폰 사선 촬영, 호모그래피 정합"}))


if __name__ == "__main__": main()
