"""One photo of a climber on a wall → every next move the model allows, graded, with the recommended pose drawn.
usage: photo_candidates.py <analysis_dir> <photo> --height 174 --wingspan 182 --weight 82
       [--route pink]            route colour (red orange yellow green sky blue purple pink white gray black); default = colour of the hand holds
       [--stance LH=H12,RH=H07,LF=H30,RF=H31]   override the limb→hold assignment read from the pose
       [--cm-per-px 0.6]         scale; default from the climber's torso in the photo (0.337 × height)
       [--coeffs file.json]      per-hold coefficients (type / pull direction); default: all unknown (judged like jugs)
       [--all-stances] [--out dir]
writes <out>/<photo>_candidates.jpg (overlay), _moves.csv, _holds.json (hold map you can edit and feed back with --holds)
Pipeline: YOLO holds + GrabCut outline (team weights) → MediaPipe pose (1 image) → scale → stance = nearest route hold under each
limb point → stance_search (reach → kinematics → statics) → recommendation = best margin, ties by least pelvis shift.
ponytail: single photo, no perspective model (uniform cm/px), hand = wrist + 0.35 forearm; a video gives the stance far more reliably
"""
import sys, os, csv, json, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from show_moves import skeleton_cm, draw_model_skel, draw_real_skel, GRADE_BGR, CYAN, WHITE
from review_sheets import COLOR, imread, imwrite

HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.dirname(HERE)
MP16 = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]     # MediaPipe 33 → our 16-point order
NEAR = 0.20                                                                   # limb point to hold outline, × torso length
HUES = [("red", 0, 8), ("orange", 8, 20), ("yellow", 20, 35), ("green", 35, 85), ("sky", 85, 100), ("blue", 100, 130), ("purple", 130, 150), ("pink", 150, 172), ("red", 172, 180)]


def outline(img, box, pad=3):
    """GrabCut seeded by the box (copied from tools/holds/holds.py, which runs its batch at import)"""
    h, w = img.shape[:2]; x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(0, x0 - pad * 3), max(0, y0 - pad * 3), min(w, x1 + pad * 3), min(h, y1 + pad * 3)
    crop = img[Y0:Y1, X0:X1]; m = np.zeros(crop.shape[:2], np.uint8)
    rect = (x0 - X0, y0 - Y0, max(2, x1 - x0), max(2, y1 - y0)); bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(crop, m, rect, bg, fg, 3, cv2.GC_INIT_WITH_RECT); fgm = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error: fgm = np.zeros_like(m)
    cnts, _ = cv2.findContours(fgm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); c = max(cnts, key=cv2.contourArea) if cnts else None
    if c is None or cv2.contourArea(c) < 0.15 * (x1 - x0) * (y1 - y0): return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.int32)
    return (cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2) + [X0, Y0]).astype(np.int32)


def colour_name(img, poly):
    mask = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(mask, [poly], 1); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[mask == 1]
    if not len(hsv): return "gray"
    h, s, v = np.median(hsv, axis=0)
    if v < 60: return "black"
    if s < 45: return "white" if v > 170 else "gray"
    return next(n for n, lo, hi in HUES if lo <= h < hi)


def detect_holds(img):
    from ultralytics import YOLO
    model = YOLO(os.path.join(TOOLS, "holds", "yolo_holds_samolego.pt")); r = model.predict(img, imgsz=1280, conf=0.25, verbose=False)[0]
    holds = []
    for k, (box, cls) in enumerate(zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.cls.cpu().numpy().astype(int))):
        poly = outline(img, tuple(box)); holds.append(dict(id=f"H{k:02d}", kind="volume" if cls == 1 else "hold", poly_px=poly, color=colour_name(img, poly)))
    return holds


def pose16(img):
    """MediaPipe pose on one image → (16,2) px (NaN when not visible), 33-point landmarks"""
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); res = None
    for variant in ("full", "heavy"):   # a climber seen from behind is a hard case for the detector → low thresholds, heavy as fallback
        buf = open(os.path.join(TOOLS, "pose", "models", f"pose_landmarker_{variant}.task"), "rb").read()   # buffer, not path: MediaPipe cannot open non-ASCII paths
        opts = vision.PoseLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_buffer=buf), running_mode=vision.RunningMode.IMAGE, num_poses=1,
                                            min_pose_detection_confidence=0.2, min_pose_presence_confidence=0.2)
        res = vision.PoseLandmarker.create_from_options(opts).detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if res.pose_landmarks: print(f"[pose] {variant}"); break
    if not res or not res.pose_landmarks: return None
    lm = res.pose_landmarks[0]; H, W = img.shape[:2]
    P = np.array([[lm[i].x * W, lm[i].y * H] if lm[i].visibility >= 0.3 else [np.nan, np.nan] for i in MP16])
    return P


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("photo")
    for k in ("height", "wingspan", "weight"): ap.add_argument("--" + k, type=float, required=True)
    ap.add_argument("--route"); ap.add_argument("--stance"); ap.add_argument("--cm-per-px", type=float); ap.add_argument("--coeffs"); ap.add_argument("--holds", help="reuse a _holds.json from an earlier run (after editing)")
    ap.add_argument("--all-stances", action="store_true"); ap.add_argument("--out"); a = ap.parse_args()
    img = imread(a.photo); s = 1280 / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img; H_, W_ = img.shape[:2]
    out = a.out or os.path.join(a.analysis_dir, "stance", "photo"); os.makedirs(out, exist_ok=True); stem = os.path.splitext(os.path.basename(a.photo))[0]
    body = S.body_from(a.height, a.wingspan, a.weight)
    # ---- holds
    if a.holds:
        hj = json.load(open(a.holds, encoding="utf-8")); holds_raw = [dict(h, poly_px=np.array(h["polygon"], float) * [W_, H_]) for h in hj["holds"]]
    else: holds_raw = detect_holds(img)
    print(f"[holds] {len(holds_raw)} detected")
    # ---- pose, scale
    P = pose16(img)
    if P is None: sys.exit("no person found in the photo")
    torso_px = float(np.linalg.norm((P[0] + P[1]) / 2 - (P[6] + P[7]) / 2))
    cpp = a.cm_per_px or (0.337 * a.height / torso_px); print(f"[scale] {cpp:.3f} cm/px (torso {torso_px:.0f} px)")
    draw_real_skel(img, P)
    # ---- stance: nearest route hold under each limb point
    hand = lambda w, e: P[w] + 0.35 * (P[w] - P[e]); limb_pt = {"LH": hand(4, 2), "RH": hand(5, 3), "LF": (P[14] + P[12]) / 2, "RF": (P[15] + P[13]) / 2}
    def nearest_hold(pt, pool):
        best = (NEAR * torso_px, None)
        for h in pool:
            if np.isfinite(pt).all():
                d = max(0.0, -cv2.pointPolygonTest(h["poly_px"].astype(np.float32), (float(pt[0]), float(pt[1])), True))
                if d < best[0]: best = (d, h["id"])
        return best[1]
    if a.route: route_col = a.route
    else:
        hand_holds = [nearest_hold(limb_pt[l], holds_raw) for l in ("LH", "RH")]; cols = [h["color"] for h in holds_raw if h["id"] in hand_holds]
        route_col = max(set(cols), key=cols.count) if cols else None
    for h in holds_raw: h["is_route"] = (h["color"] == route_col) or h["kind"] == "volume"
    print(f"[route] colour {route_col} → {sum(h['is_route'] for h in holds_raw)} route holds")
    stance = {l: nearest_hold(limb_pt[l], [h for h in holds_raw if h["is_route"]]) for l in S.LIMBS}
    if a.stance: stance.update({k: (v if v.startswith("H") else "H" + v) for k, v in (kv.split("=") for kv in a.stance.split(","))})
    print("[stance]", stance, "| known", sum(1 for v in stance.values() if v))
    # ---- hold map in the engine's format (uniform scale)
    hm = dict(frameW=W_, frameH=H_, scale=dict(a=cpp, b=0.0), holds=[dict(id=h["id"], kind=h["kind"], color=h["color"], is_route=h["is_route"], polygon=(h["poly_px"] / [W_, H_]).tolist(), bbox=None) for h in holds_raw])
    json.dump(hm, open(os.path.join(out, stem + "_holds.json"), "w", encoding="utf-8"), ensure_ascii=False)
    Hm = S.load_holds(hm); co = S.coeff_table(a.coeffs or os.path.join(out, stem + "_coeffs.json"), Hm)
    # ---- search
    J = S.joints(body, S.make_grid([(Hm[h]["x"], Hm[h]["y"]) for h in stance.values() if h] or [(h["x"], h["y"]) for h in Hm.values()], body))
    reach = S.reach_sets(stance, Hm, body, J, any_hold=False); rows = S.search_moves(stance, Hm, body, co, J, reach)
    print("[reach]", {l: len(v) for l, v in reach.items()}); print(S.funnel(rows))
    if not S.complete(stance): print("[note] a limb is unknown → statics skipped (kin_only). Give --stance to fix it.")
    hip0 = (P[6] + P[7]) / 2; hip_cm = np.array([(hip0[0] - W_ / 2) * cpp, (H_ - hip0[1]) * cpp])
    def nearest_feasible(st):
        idx = np.flatnonzero(S.feasible(st, Hm, body, J))
        if not len(idx): return None
        d = np.hypot(J["hip"][idx, 0] - hip_cm[0], J["hip"][idx, 1] - hip_cm[1]); k = idx[d.argmin()]; return J["hip"][k], float(J["lean"][k]), float(d.min())
    ranked = []
    for r in rows:
        if not r["kin"]: continue
        nf = nearest_feasible({**stance, r["limb"]: r["hold"]})
        if nf: ranked.append((r["margin_end"] or 0, -nf[2], r, nf))
    ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    # ---- overlay
    cm_to_px = lambda q: np.array([q[0] / cpp + W_ / 2, H_ - q[1] / cpp])
    for h in holds_raw:
        if h["is_route"]: cv2.polylines(img, [h["poly_px"].astype(np.int32)], True, (190, 190, 190), 1); cv2.putText(img, h["id"], tuple(h["poly_px"].mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
    for r in rows:
        if r["kin"]: cv2.polylines(img, [next(h for h in holds_raw if h["id"] == r["hold"])["poly_px"].astype(np.int32)], True, GRADE_BGR[r["grade"]], 2)
    for l, hid in stance.items():
        if hid: pp = next(h for h in holds_raw if h["id"] == hid)["poly_px"].astype(np.int32); cv2.polylines(img, [pp], True, COLOR[l], 3); cv2.putText(img, l, (pp[:, 0].min(), pp[:, 1].min() - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR[l], 2, cv2.LINE_AA)
    for n, (mg, _, r, nf) in enumerate(ranked[:5], 1):
        pp = next(h for h in holds_raw if h["id"] == r["hold"])["poly_px"].astype(np.int32); cv2.putText(img, f"#{n} {r['limb']}", (pp[:, 0].max() + 4, pp[:, 1].min() + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, CYAN, 2, cv2.LINE_AA)
        if n == 1: cv2.polylines(img, [pp], True, CYAN, 4); draw_model_skel(img, skeleton_cm(body, nf[0], nf[1], {**stance, r["limb"]: r["hold"]}, Hm), cm_to_px, CYAN)
    head = np.full((60, W_, 3), 25, np.uint8)
    st_txt = " ".join(f"{l}={stance[l] or '?'}" for l in S.LIMBS)
    cv2.putText(head, f"{stem}  stance {st_txt}  route {route_col}  {S.funnel(rows)}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    cv2.putText(head, "white=pose  colored=stance holds  grade: green safe / yellow marginal / red impossible  cyan=#1 recommendation + model pose (#1..#5 ranked)", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    imwrite(os.path.join(out, stem + "_candidates.jpg"), np.vstack([head, img]))
    with open(os.path.join(out, stem + "_moves.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "limb", "hold", "grade", "margin_end", "margin_during", "pelvis_shift_cm"]); w.writeheader()
        for n, (mg, nd, r, nf) in enumerate(ranked, 1): w.writerow(dict(rank=n, limb=r["limb"], hold=r["hold"], grade=r["grade"], margin_end=r["margin_end"], margin_during=r["margin_during"], pelvis_shift_cm=round(-nd, 1)))
    for n, (mg, nd, r, nf) in enumerate(ranked[:10], 1): print(f"  #{n} {r['limb']} -> {r['hold']}  grade {r['grade']}  margin {r['margin_end']}  pelvis shift {-nd:.0f} cm")
    if a.all_stances: st = S.search_stances(stance, Hm, body, co, J, reach); print(S.funnel(st, "stances"))
    print("wrote", out)


if __name__ == "__main__": main()
