"""Stance corpus from the success footage: for every video, the sequence of held stances (which hold under each of the
four limbs + pelvis position / torso lean) and the one-limb moves between them.
usage: stance_corpus.py <analysis_dir> [--videos IMG_0484,IMG_0485]
reads  poseFrames/<stem>.json, contacts/<stem>.json (intervals + wall alignment M), holdmaps/<G>.json, inventory/inventory.csv,
       failures/<stem>.json (attempt windows, optional)
writes stance/corpus_stances.csv, stance/corpus_moves.csv, stance/corpus_summary.txt

Limb → hold per frame: contact interval if any; else the nearest hold while the limb is still (route holds first);
else the previous hold is carried while the limb has not moved away (or is occluded, for at most CARRY_S).
A stance = all four assignments unchanged for >= MIN_S while climbing (feet off the mat). A move = two consecutive stances
that differ in exactly one limb, the new hold not None. Pelvis/lean/shoulders are medians over the stance, in wall cm.
ponytail: rule-based gap filling; the team's judge-v2 plan replaces this with a learned contact model
"""
import sys, os, csv, json, argparse
from collections import Counter
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S

LIMBS = S.LIMBS
NEAR, STILL, MIN_S, CARRY_D, CARRY_S, VIS, GAP_S, MOVE_GAP_S = 0.15, 0.6, 0.5, 0.30, 1.0, 0.3, 0.2, 3.0   # torso units / seconds
# poseFrames joint order: 0 LS 1 RS 2 LE 3 RE 4 LW 5 RW 6 LH 7 RH 8 LK 9 RK 10 LA 11 RA 12 LHe 13 RHe 14 LT 15 RT
LIMB_PT = {"LH": lambda P: P[:, 4] + 0.35 * (P[:, 4] - P[:, 2]), "RH": lambda P: P[:, 5] + 0.35 * (P[:, 5] - P[:, 3]),
           "LF": lambda P: (P[:, 14] + P[:, 12]) / 2, "RF": lambda P: (P[:, 15] + P[:, 13]) / 2}


def to_cm(pt, hm):
    """group-wall px (x right, y down) → wall cm (x right, y up), same model as stance_search.load_holds"""
    W, H, s = hm["frameW"], hm["frameH"], hm["scale"]; a, b = s["a"], s["b"]; x, y = pt
    return float((x - W / 2) * (a + b * y)), float(a * (H - y) + b * (H * H - y * y) / 2)


def video_path(A, stem):
    """the video file next to the analysis folder: IMG_xxxx.MOV (10/20) or <stem>.mp4 (10/26 phone clips)"""
    for ext in (".MOV", ".mp4", ".MP4", ".mov"):
        p = os.path.join(A, "..", stem + ext)
        if os.path.exists(p): return p
    return os.path.join(A, "..", stem + ".MOV")


def video_to_wall(ct, hm):
    """callable: points (…,2) in video px (normalised × size) → group-wall px. Affine M (old videos, video resized to the wall size)
    or homography H (new videos, from the original video size ct['video_size'])"""
    if ct.get("H"):
        Hm = np.array(ct["H"], float)
        return lambda P: cv2.perspectiveTransform(P.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(P.shape), tuple(ct["video_size"])
    M = np.array(ct["M"], float) if ct.get("M") else np.array([[1, 0, 0], [0, 1, 0]], float)
    return lambda P: P @ M[:, :2].T + M[:, 2], (hm["frameW"], hm["frameH"])


def wall_to_video(ct, hm, work_w):
    """callable: group-wall px → video px at working width work_w (for drawing on frames)"""
    if ct.get("H"):
        Hi = np.linalg.inv(np.array(ct["H"], float)); k = work_w / ct["video_size"][0]
        return lambda P: cv2.perspectiveTransform(np.asarray(P, np.float64).reshape(-1, 1, 2), Hi).reshape(np.shape(P)) * k   # keeps the input shape, (2,) included
    Mi = cv2.invertAffineTransform(np.array(ct["M"], float)) if ct.get("M") else np.array([[1, 0, 0], [0, 1, 0]], float); k = work_w / hm["frameW"]
    return lambda P: (np.asarray(P, float) @ Mi[:, :2].T + Mi[:, 2]) * k


def load_video(A, stem, hm):
    pf = json.load(open(os.path.join(A, "poseFrames", stem + ".json"), encoding="utf-8")); ct = json.load(open(os.path.join(A, "contacts", stem + ".json"), encoding="utf-8"))
    t = np.array([f["t"] for f in pf["frames"]]); f2w, (W, H) = video_to_wall(ct, hm)
    raw = np.array([[p if p is not None else [np.nan] * 3 for p in f["points"]] if f["points"] else [[np.nan] * 3] * 16 for f in pf["frames"]], float)
    P = raw[..., :2] * [W, H]; vis = raw[..., 2] < VIS; P[vis] = 0; P = f2w(P); P[vis] = np.nan
    return t, P, ct["intervals"], pf["fps"]


def assign_limbs(t, P, intervals, fps, holds_px, route_ids, tl):
    """{limb: list of hold id or None per frame}"""
    polys = {k: v.astype(np.float32) for k, v in holds_px.items()}; route_set = set(route_ids)
    def nearest(pt, ids, lim):
        best = (lim, None)
        for k in ids:
            d = -cv2.pointPolygonTest(polys[k], (float(pt[0]), float(pt[1])), True); d = max(d, 0.0)
            if d < best[0]: best = (d, k)
        return best[1]
    out = {}
    for limb, fn in LIMB_PT.items():
        pt = fn(P); v = np.r_[np.nan, np.linalg.norm(np.diff(pt, axis=0), axis=1)] * fps / tl
        a = [None] * len(t)
        for iv in intervals:
            if iv["limb"] == limb:
                for i in np.flatnonzero((t >= iv["t0"]) & (t <= iv["t1"])): a[i] = iv["hold"]
        dist = lambda p, k: max(-cv2.pointPolygonTest(polys[k], (float(p[0]), float(p[1])), True), 0.0)
        last, last_pt, last_t = None, None, -1e9   # last genuine (interval / still) assignment and where the limb was then
        for i in range(len(t)):
            ok = np.isfinite(pt[i]).all()
            if a[i] is not None and (a[i] not in route_set or (ok and dist(pt[i], a[i]) > 2 * NEAR * tl)): a[i] = None   # off-route, or the point says far away
            genuine = a[i] is not None
            if a[i] is None and ok and v[i] < STILL:                                   # still limb near a hold
                a[i] = nearest(pt[i], route_ids, NEAR * tl); genuine = a[i] is not None   # route holds + volumes only: an off-route hold next to the hand is a mis-assignment, not a contact
            if a[i] is None and last is not None and t[i] - last_t <= CARRY_S:          # carry the previous hold while the limb stays put
                if not ok or np.linalg.norm(pt[i] - last_pt) <= CARRY_D * tl: a[i] = last
            if genuine: last, last_t = a[i], t[i]; last_pt = pt[i] if ok else last_pt
        # drop blips shorter than GAP_S
        j = 0
        while j < len(a):
            k = j
            while k < len(a) and a[k] == a[j]: k += 1
            if t[k - 1] - t[j] < GAP_S and j > 0 and k < len(a) and a[j - 1] == a[k]: a[j:k] = [a[j - 1]] * (k - j)
            j = k
        out[limb] = a
    return out


def climbing_mask(t, P, tl):
    ank = np.nanmax(P[:, [10, 11], 1], axis=1); floor = np.nanpercentile(ank, 97)
    return ank < floor - 0.25 * tl


def stances_of(t, P, assign, climbing, hm, stem, g, person, attempts):
    """run-length over the 4-tuple of assignments → stance rows"""
    key = [tuple(assign[l][i] for l in LIMBS) if climbing[i] else None for i in range(len(t))]
    rows, j = [], 0
    while j < len(t):
        k = j
        while k < len(t) and key[k] == key[j]: k += 1
        if key[j] is not None and t[k - 1] - t[j] >= MIN_S:
            sl = slice(j, k); hip = np.nanmedian((P[sl, 6] + P[sl, 7]) / 2, axis=0); sh = np.nanmedian((P[sl, 0] + P[sl, 1]) / 2, axis=0)
            if np.isfinite(hip).all() and np.isfinite(sh).all():
                d = sh - hip; lean = float(np.degrees(np.arctan2(d[0], -d[1])))   # image y down → + = shoulders right of hips
                hx, hy = to_cm(hip, hm); sx, sy = to_cm(sh, hm)
                att = next((n for n, a in enumerate(attempts, 1) if a["t_start"] - 0.5 <= t[j] <= a["t_end"] + 0.5), 0)
                rows.append(dict(video=stem, problem=g, person=person, attempt=att, t0=round(float(t[j]), 2), t1=round(float(t[k - 1]), 2),
                                 **{l: key[j][n] or "" for n, l in enumerate(LIMBS)}, known=sum(1 for h in key[j] if h),
                                 pelvis_x=round(hx, 1), pelvis_y=round(hy, 1), lean=round(lean, 1), shoulder_x=round(sx, 1), shoulder_y=round(sy, 1)))
        j = k
    return rows


def apply_review(st, A):
    """stance/review/stances_review.csv (from review_sheets.py): <limb>_ok y/n, <limb>_fix hold id or '-' when n.
    A stance matches a review row by video and t0 (±0.3 s). reviewed = some answer given, verified = all four limbs answered."""
    p = os.path.join(A, "stance", "review", "stances_review.csv"); rev = {}
    if os.path.exists(p):
        for r in csv.DictReader(open(p, encoding="utf-8-sig")): rev.setdefault(r["video"], []).append(r)
    for s in st:
        s["reviewed"] = s["verified"] = 0
        m = next((r for r in rev.get(s["video"], []) if abs(float(r["t0"]) - s["t0"]) <= 0.3), None)
        oks = [m.get(l + "_ok", "").strip().lower() for l in LIMBS] if m else []
        if not any(oks): continue
        s["reviewed"] = 1
        for l, ok in zip(LIMBS, oks):
            if ok == "n":
                fix = m.get(l + "_fix", "").strip().upper()
                s[l] = "" if fix in ("", "-") else (fix if "-" in fix else f"{s['problem']}-{'H' + fix if fix.isdigit() else fix}")
        s["known"] = sum(1 for l in LIMBS if s[l]); s["verified"] = int(all(o in ("y", "n") for o in oks))
    return st


def merge_fragments(st):
    """consecutive stances whose known limbs agree are one stance split by a detection gap (a limb dropped out of the pose
    for a moment) → merge them. Unknown limbs take the neighbour's hold; pelvis / lean / shoulders come from the fragment
    with the most known limbs (longest on ties). reviewed / verified carry over if any fragment had them."""
    out = []
    for s in st:
        s = dict(s); s.setdefault("frags", 1)
        a = out[-1] if out else None
        if a and s["attempt"] == a["attempt"] and s["t0"] - a["t1"] <= MOVE_GAP_S and all(not (a[l] and s[l]) or a[l] == s[l] for l in LIMBS):
            rep = s if (s["known"], s["t1"] - s["t0"]) > (a["rep_known"], a["rep_len"]) else a
            m = dict(a); m.update({l: a[l] or s[l] for l in LIMBS}); m["t1"] = s["t1"]; m["known"] = sum(1 for l in LIMBS if m[l])
            for k in ("pelvis_x", "pelvis_y", "lean", "shoulder_x", "shoulder_y"): m[k] = rep[k]
            m["rep_known"], m["rep_len"] = (s["known"], s["t1"] - s["t0"]) if rep is s else (a["rep_known"], a["rep_len"])
            m["reviewed"] = max(a["reviewed"], s["reviewed"]); m["verified"] = max(a["verified"], s["verified"]); m["frags"] = a["frags"] + 1
            out[-1] = m
        else:
            s["rep_known"], s["rep_len"] = s["known"], s["t1"] - s["t0"]; out.append(s)
    for s in out: s.pop("rep_known"), s.pop("rep_len")
    return out


def moves_of(st):
    out = []
    for a, b in zip(st, st[1:]):
        if b["t0"] - a["t1"] > MOVE_GAP_S or a["attempt"] != b["attempt"]: continue
        ch = [l for l in LIMBS if a[l] != b[l]]
        if len(ch) == 1 and b[ch[0]]:
            out.append(dict(video=a["video"], problem=a["problem"], person=a["person"], attempt=a["attempt"], t_from=a["t1"], t_to=b["t0"],
                            t_from_mid=round((a["t0"] + a["t1"]) / 2, 2), t_to_mid=round((b["t0"] + b["t1"]) / 2, 2),   # pelvis/lean are stance medians → compare at the stance middles
                            **{l + "_from": a[l] for l in LIMBS}, limb=ch[0], hold_to=b[ch[0]], known_from=a["known"], known_to=b["known"],
                            full=int(a["known"] == 4 and b["known"] == 4), verified=int(a["verified"] and b["verified"]),
                            pelvis_x_from=a["pelvis_x"], pelvis_y_from=a["pelvis_y"], lean_from=a["lean"],
                            pelvis_x_to=b["pelvis_x"], pelvis_y_to=b["pelvis_y"], lean_to=b["lean"], shoulder_x_to=b["shoulder_x"], shoulder_y_to=b["shoulder_y"]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--videos"); a = ap.parse_args(); A = a.analysis_dir
    inv = {r["영상"]: r for r in csv.DictReader(open(os.path.join(A, "inventory", "inventory.csv"), encoding="utf-8-sig"))}
    stems = a.videos.split(",") if a.videos else sorted(s for s, r in inv.items() if r["사람(확정)"].startswith("P") and r["문제(자동)"] != "G14"
                                                      and os.path.exists(os.path.join(A, "contacts", s + ".json")))
    hms, S_rows, M_rows, per = {}, [], [], []
    for stem in stems:
        g, person = inv[stem]["문제(자동)"], inv[stem]["사람(확정)"]
        if g not in hms: hms[g] = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8"))
        hm = hms[g]; W, H = hm["frameW"], hm["frameH"]
        holds_px = {h["id"]: np.array(h["polygon"], float) * [W, H] for h in hm["holds"] if h.get("polygon")}
        route_ids = [h["id"] for h in hm["holds"] if (h.get("is_route") or h.get("kind") == "volume") and h["id"] in holds_px]
        t, P, intervals, fps = load_video(A, stem, hm); tl = float(np.nanmedian(np.linalg.norm((P[:, 0] + P[:, 1]) / 2 - (P[:, 6] + P[:, 7]) / 2, axis=1)))
        fp = os.path.join(A, "failures", stem + ".json"); attempts = json.load(open(fp, encoding="utf-8"))["attempts"] if os.path.exists(fp) else []
        assign = assign_limbs(t, P, intervals, fps, holds_px, route_ids, tl)
        st = merge_fragments(apply_review(stances_of(t, P, assign, climbing_mask(t, P, tl), hm, stem, g, person, attempts), A)); mv = moves_of(st)
        S_rows += st; M_rows += mv; per.append((stem, g, len(st), sum(r["known"] == 4 for r in st), len(mv), sum(m["full"] for m in mv)))
        print(f"{stem} {g} {person}: stances {len(st)} (4-known {per[-1][3]}) moves {len(mv)} (full {per[-1][5]})")
    os.makedirs(os.path.join(A, "stance"), exist_ok=True)
    for name, rows in (("corpus_stances.csv", S_rows), ("corpus_moves.csv", M_rows)):
        with open(os.path.join(A, "stance", name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = [f"videos {len(per)} | stances {len(S_rows)} (merged from {sum(r['frags'] for r in S_rows)} fragments) | stances with 4 limbs known {sum(r['known'] == 4 for r in S_rows)} | known dist {dict(sorted(Counter(r['known'] for r in S_rows).items()))}",
         f"reviewed stances {sum(r['reviewed'] for r in S_rows)} | verified (all 4 limbs answered) {sum(r['verified'] for r in S_rows)} | verified with 4 known {sum(r['verified'] and r['known'] == 4 for r in S_rows)}",
         f"moves {len(M_rows)} | full (4 known at both ends) {sum(m['full'] for m in M_rows)} | full & verified {sum(m['full'] and m['verified'] for m in M_rows)} | moving limb {dict(Counter(m['limb'] for m in M_rows if m['full']))}",
         f"full moves per video (top 10): {sorted(((p[0], p[5]) for p in per), key=lambda x: -x[1])[:10]}",
         f"full moves per problem: {dict(sorted(Counter(m['problem'] for m in M_rows if m['full']).items()))}",
         f"stance length s (4-known): median {np.median([r['t1'] - r['t0'] for r in S_rows if r['known'] == 4]) if any(r['known'] == 4 for r in S_rows) else float('nan'):.2f}"]
    open(os.path.join(A, "stance", "corpus_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n" + "\n".join(L))


if __name__ == "__main__": main()
