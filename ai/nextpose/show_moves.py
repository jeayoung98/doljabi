"""Pictures of the evaluation, one per move, with stick figures:
  before : real frame before the move. White = MediaPipe skeleton. Cyan = the model's top recommendation (which limb to
           which hold, and the whole-body pose it allows for that stance). Recommended hold outlined cyan, labelled REC.
  after  : real frame after the move. White = real skeleton. Cyan = the pose the model allows for the stance the climber
           actually took (nearest allowed pelvis to the real one). Real hold outlined white, labelled REAL.
  model  : the wall. The moving limb's candidates coloured by grade, allowed-pelvis cloud, real pelvis (white X), nearest
           allowed pelvis (magenta +), the model skeleton for the real move.
usage: show_moves.py <analysis_dir> [--verified] [--limit N]
writes stance/show/<k>_<video>_<limb>.jpg and stance/show/index.html
Model skeleton: pelvis + lean from the judge; shoulders/hips from the body model; hands and feet at the nearest outline
point of their holds; elbows and knees by 2-link IK in the wall plane (bent outward). ponytail: planar IK, no z.
"""
import sys, os, csv, json, argparse, html
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from review_sheets import COLOR, imread, imwrite, WORK_W
from stance_corpus import VIS, wall_to_video, video_path
from fit_pose import model_joints

GRADE_BGR = {"safe": (80, 200, 80), "marginal": (0, 200, 255), "impossible": (0, 0, 230), "unreachable": (110, 110, 110), "kin_only": (200, 160, 60)}
CYAN, WHITE, MAG = (255, 230, 0), (255, 255, 255), (255, 0, 255)
PANEL_H = 900
# MediaPipe 16-point order in poseFrames: 0 LS 1 RS 2 LE 3 RE 4 LW 5 RW 6 LH 7 RH 8 LK 9 RK 10 LA 11 RA 12 LHe 13 RHe 14 LT 15 RT
REAL_EDGES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7), (6, 8), (8, 10), (7, 9), (9, 11), (10, 12), (12, 14), (10, 14), (11, 13), (13, 15), (11, 15)]


def cm_to_px(x, y, hm):
    """wall cm (y up) → group-wall px (y down); inverse of the scale model cm_per_px = a + b*y_px"""
    W, H, s = hm["frameW"], hm["frameH"], hm["scale"]; a, b = s["a"], s["b"]
    if abs(b) < 1e-9: yp = H - y / a
    else:
        A, B, C = b / 2, a, -(a * H + b * H * H / 2 - y); r = np.sqrt(max(0.0, B * B - 4 * A * C)); cands = [(-B + r) / (2 * A), (-B - r) / (2 * A)]
        yp = min(cands, key=lambda v: abs(v - H / 2))
    return np.array([x / (a + b * yp) + W / 2, yp])


def skeleton_cm(body, hip, lean, stance, holds, coeffs=None):
    """named joints (wall-plane cm) of the model's pose for `stance` at pelvis `hip` / lean. Elbows and knees come from the
    engine's 3-D IK (bent away from the wall and outward) and are projected onto the wall plane. With coeffs the hands and feet sit
    where the statics loads them (S.chosen_grips), else at the kinematic grip point"""
    Jn = S.joints(body, dict(x=np.array([hip[0]]), y=np.array([hip[1]]), lean=np.array([lean]))); J = {k: v[0] for k, v in Jn.items() if k != "lean"}
    ch = S.chosen_grips(stance, holds, coeffs, body, Jn) if coeffs is not None else {}
    pts = {"hip": J["hip"], "sh": J["shoulder"], "head": J["shoulder"] + 0.22 * (J["shoulder"] - J["hip"]),
           "LS": J["LH"], "RS": J["RH"], "LHip": J["LF"], "RHip": J["RF"]}
    for l in S.LIMBS:
        if stance.get(l):
            g = S.limb_geom(body, Jn, l, holds[stance[l]], end=ch.get(l)); pts[l + "_end"] = g["end"][0, :2]; pts[l + "_mid"] = g["mid"][0, :2]
        else:   # free limb: hanging straight down
            L = body["arm"] if l[1] == "H" else body["leg"]; s1 = (S.ARM_SPLIT if l[1] == "H" else S.LEG_SPLIT)[0]
            pts[l + "_end"] = J[l] + np.array([0.0, -0.5 * L]); pts[l + "_mid"] = J[l] + np.array([0.0, -0.5 * L * s1])
    return pts


def draw_model_skel(img, pts, to_img, color, thick=4, mids_thin=True):
    """trunk, shoulders, hips and the hand/foot points are what the model decides (solid). Elbows and knees from the fixed
    bend preference are a guess → drawn thin (mids_thin); fitted ones (fit_pose.py) are drawn solid"""
    P = {k: tuple(int(round(v)) for v in to_img(p)) for k, p in pts.items()}; tm = 2 if mids_thin else thick
    for a, b in [("hip", "sh"), ("LHip", "RHip"), ("LS", "RS")]: cv2.line(img, P[a], P[b], color, thick, cv2.LINE_AA)
    for l, root in zip(S.LIMBS, ["LS", "RS", "LHip", "RHip"]):
        cv2.line(img, P[root], P[l + "_mid"], color, tm, cv2.LINE_AA); cv2.line(img, P[l + "_mid"], P[l + "_end"], color, tm, cv2.LINE_AA)
        cv2.circle(img, P[l + "_mid"], 4 if mids_thin else 6, color, 1 if mids_thin else -1); cv2.circle(img, P[l + "_end"], 9, color, 3)
    cv2.circle(img, P["head"], 11, color, thick); cv2.circle(img, P["hip"], 7, color, -1)


def draw_real_skel(img, P, color=WHITE, thick=2):
    for a, b in REAL_EDGES:
        if np.isfinite(P[a]).all() and np.isfinite(P[b]).all(): cv2.line(img, tuple(P[a].astype(int)), tuple(P[b].astype(int)), color, thick, cv2.LINE_AA)
    for p in P:
        if np.isfinite(p).all(): cv2.circle(img, tuple(p.astype(int)), 4, color, -1)


def nearest_feasible(stance, holds, body, J, hip_xy):
    idx = np.flatnonzero(S.feasible(stance, holds, body, J))
    if not len(idx): return None
    d = np.hypot(J["hip"][idx, 0] - hip_xy[0], J["hip"][idx, 1] - hip_xy[1]); k = idx[d.argmin()]
    return J["hip"][k], float(J["lean"][k]), float(d.min())


def frame_at(A, stem, t):
    cap = cv2.VideoCapture(video_path(A, stem)); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, fr = cap.read(); cap.release()
    if not ok: return None, None
    fr = cv2.resize(fr, (WORK_W, int(fr.shape[0] * WORK_W / fr.shape[1]))); FW, FH = fr.shape[1], fr.shape[0]
    pf = json.load(open(os.path.join(A, "poseFrames", stem + ".json"), encoding="utf-8")); tt = np.array([f["t"] for f in pf["frames"]]); i = int(np.argmin(np.abs(tt - t)))
    raw = np.array([p if p is not None else [np.nan] * 3 for p in pf["frames"][i]["points"]], float) if pf["frames"][i]["points"] else np.full((16, 3), np.nan)
    P = raw[:, :2] * [FW, FH]; P[raw[:, 2] < VIS] = np.nan
    return fr, P


def crop_to(img, pts_list, tag):
    FW, FH = img.shape[1], img.shape[0]; xy = np.array([p for p in pts_list if np.isfinite(p).all()] or [[FW / 2, FH / 2]])
    x0, y0 = xy.min(0); x1, y1 = xy.max(0); mx, my = 0.2 * (x1 - x0) + 60, 0.15 * (y1 - y0) + 60
    crop = img[int(max(0, y0 - my)):int(min(FH, y1 + my)), int(max(0, x0 - mx)):int(min(FW, x1 + mx))]
    s = PANEL_H / crop.shape[0]; crop = cv2.resize(crop, None, fx=s, fy=s)
    cv2.putText(crop, tag, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA); return crop


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--verified", action="store_true"); ap.add_argument("--limit", type=int); a = ap.parse_args(); A = a.analysis_dir
    S.GRID["static_samples"] = 10; out = os.path.join(A, "stance", "show"); os.makedirs(out, exist_ok=True)
    moves = [m for m in csv.DictReader(open(os.path.join(A, "stance", "corpus_moves.csv"), encoding="utf-8-sig")) if m["full"] == "1" and (not a.verified or m.get("verified") == "1")][: a.limit]
    climbers = {list(r.values())[0]: r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig"))}
    fit_path = os.path.join(A, "stance", "fit_pose.csv")   # from fit_pose.py: fitted pelvis / lean / swivel angles per move
    fits = {(r["video"], r["limb"], r["hold_to"]): r for r in csv.DictReader(open(fit_path, encoding="utf-8-sig"))} if os.path.exists(fit_path) else {}
    cards = []
    for k, m in enumerate(moves, 1):
        g, p, stem = m["problem"], m["person"], m["video"]; c = climbers[p]; body = S.body_row(c)
        hm = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); H = S.load_holds(hm); co = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), H)
        ct = json.load(open(os.path.join(A, "contacts", stem + ".json"), encoding="utf-8"))
        wall_to_frame = wall_to_video(ct, hm, WORK_W)
        cm_to_frame = lambda q: wall_to_frame(cm_to_px(q[0], q[1], hm)); cm_to_wall = lambda q: cm_to_px(q[0], q[1], hm)
        frm = {l: m[l + "_from"] for l in S.LIMBS}; limb, to = m["limb"], m["hold_to"]; nxt = {**frm, limb: to}
        p_from = np.array([float(m["pelvis_x_from"]), float(m["pelvis_y_from"])]); p_to = np.array([float(m["pelvis_x_to"]), float(m["pelvis_y_to"])]); ln_to = float(m["lean_to"])
        # ---- model: candidates from the stance before the move, the real move, the top recommendation
        J = S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in nxt.values()], body)); reach = S.reach_sets(frm, H, body, J, any_hold=False)
        rows_all = S.search_moves(frm, H, body, co, J, reach); rows = {r["hold"]: r for r in rows_all if r["limb"] == limb}
        kin_real = bool(S.feasible(nxt, H, body, S.joints(body, dict(x=p_to[:1], y=p_to[1:], lean=np.array([ln_to]))))[0])
        near = nearest_feasible(nxt, H, body, J, p_to)
        rec, rec_near = None, None
        sc = lambda r: min(r["margin_end"] or 0, r["margin_during"] if r.get("margin_during") is not None else (r["margin_end"] or 0))   # weakest phase of the move
        for r in sorted([r for r in rows_all if r["kin"]], key=lambda r: -sc(r)):   # ponytail: ties → least pelvis shift
            st_r = {**frm, r["limb"]: r["hold"]}; nf = nearest_feasible(st_r, H, body, J, p_from)
            if nf and (rec is None or (sc(r), -nf[2]) > (sc(rec), -rec_near[2])): rec, rec_near = r, nf
        # ---- before frame: real skeleton + recommended pose
        fb, Pb = frame_at(A, stem, float(m.get("t_from_mid") or m["t_from"]))
        if fb is not None:
            for l, h in frm.items():
                if h: cv2.polylines(fb, [wall_to_frame(H[h]["poly_px"]).astype(np.int32)], True, COLOR[l], 2)
            draw_real_skel(fb, Pb)
            if rec:
                pp = wall_to_frame(H[rec["hold"]]["poly_px"]).astype(np.int32); cv2.polylines(fb, [pp], True, CYAN, 4)
                cv2.putText(fb, f"REC {rec['limb']}", (pp[:, 0].min(), pp[:, 1].min() - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, CYAN, 2, cv2.LINE_AA)
                draw_model_skel(fb, skeleton_cm(body, rec_near[0], rec_near[1], {**frm, rec["limb"]: rec["hold"]}, H), cm_to_frame, CYAN)
            panel_b = crop_to(fb, list(Pb) + [q for h in frm.values() if h for q in wall_to_frame(H[h]["poly_px"])], "before: white=real, cyan=recommended")
        else: panel_b = np.full((PANEL_H, 500, 3), 40, np.uint8)
        # ---- after frame: real skeleton + model pose for the real move
        fa, Pa = frame_at(A, stem, float(m.get("t_to_mid") or m["t_to"]))
        if fa is not None:
            for l, h in nxt.items():
                if h: cv2.polylines(fa, [wall_to_frame(H[h]["poly_px"]).astype(np.int32)], True, COLOR[l], 2)
            pp = wall_to_frame(H[to]["poly_px"]).astype(np.int32); cv2.polylines(fa, [pp], True, WHITE, 4)
            cv2.putText(fa, f"REAL {limb}", (pp[:, 0].min(), pp[:, 1].min() - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)
            draw_real_skel(fa, Pa)
            ft = fits.get((stem, limb, to))
            if ft:   # fitted pose: elbows/knees solved against the real joints → solid
                mj = model_joints(body, H, nxt, [float(ft["fit_px"]), float(ft["fit_py"]), float(ft["fit_lean"])] + [np.radians(float(ft[f"phi_{l}"])) for l in S.LIMBS])
                mj["head"] = mj["sh"] + 0.22 * (mj["sh"] - mj["hip"]); draw_model_skel(fa, {k: v for k, v in mj.items() if k != "angles"}, cm_to_frame, CYAN, thick=4, mids_thin=False)
            elif near: draw_model_skel(fa, skeleton_cm(body, near[0], near[1], nxt, H), cm_to_frame, CYAN)
            panel_a = crop_to(fa, list(Pa) + [q for h in nxt.values() if h for q in wall_to_frame(H[h]["poly_px"])], "after: white=real, cyan=model fitted to real joints" if ft else "after: white=real, cyan=model for real move")
        else: panel_a = np.full((PANEL_H, 500, 3), 40, np.uint8)
        # ---- wall panel
        wall = imread(os.path.join(A, "inventory", "groups", g + "_wall.jpg")); ov = wall.copy()
        for hid, h in H.items():
            if h["route"]: cv2.polylines(wall, [h["poly_px"].astype(np.int32)], True, (170, 170, 170), 1)
        feas = np.flatnonzero(S.feasible(nxt, H, body, J))
        for i in feas[:: max(1, len(feas) // 400)]: cv2.circle(ov, tuple(cm_to_wall(J["hip"][i]).astype(int)), 4, CYAN, -1)
        wall = cv2.addWeighted(ov, 0.3, wall, 0.7, 0)
        for hid, r in rows.items(): cv2.polylines(wall, [H[hid]["poly_px"].astype(np.int32)], True, GRADE_BGR[r["grade"]], 2)
        for l, hid in frm.items():
            if hid: cv2.polylines(wall, [H[hid]["poly_px"].astype(np.int32)], True, COLOR[l], 2)
        pp = H[to]["poly_px"].astype(np.int32); cv2.polylines(wall, [pp], True, WHITE, 4); cv2.putText(wall, f"REAL {limb}", (pp[:, 0].min(), pp[:, 1].min() - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        cv2.drawMarker(wall, tuple(cm_to_wall(p_to).astype(int)), WHITE, cv2.MARKER_TILTED_CROSS, 26, 3)
        if near:
            cv2.drawMarker(wall, tuple(cm_to_wall(near[0]).astype(int)), MAG, cv2.MARKER_CROSS, 26, 3)
            draw_model_skel(wall, skeleton_cm(body, near[0], near[1], nxt, H), cm_to_wall, CYAN, 3)
        wall = cv2.resize(wall, None, fx=PANEL_H / wall.shape[0], fy=PANEL_H / wall.shape[0])
        cv2.putText(wall, "model: candidates + allowed pelvis", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
        # ---- compose
        canvas = np.hstack([panel_b, panel_a, wall]); head = np.full((96, canvas.shape[1], 3), 25, np.uint8)
        r = rows.get(to); grade = r["grade"] if r else "unreachable"; n_ok = sum(x["grade"] in ("safe", "marginal") for x in rows.values())
        l1 = f"#{k} {stem} {g} {p} {m['t_from']}->{m['t_to']}s   real move {limb} -> {to}   grade {grade}"
        l2 = (f"real next hold in reach {to in reach[limb]} | real pose passes kinematics {kin_real} | nearest allowed pelvis {near[2]:.1f} cm from real" if near else "no feasible pelvis for the real stance") + f" | candidates for {limb}: {len(rows)} (ok {n_ok})"
        l3 = f"model recommendation: {rec['limb']} -> {rec['hold']} (grade {rec['grade']}, margin end {rec['margin_end']} during {rec.get('margin_during')}; ties broken by least pelvis shift)" if rec else "model recommendation: none"
        ft = fits.get((stem, limb, to))
        if ft: l2 += f" | fitted pose: elbow/knee err {ft['elbow_knee_err_fit']} cm (default bend {ft['elbow_knee_err_default']})"
        for i, (txt, col, sz) in enumerate([(l1, WHITE, 0.7), (l2, (200, 200, 200), 0.55), (l3, CYAN, 0.55)]): cv2.putText(head, txt, (10, 28 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, sz, col, 2 if i == 0 else 1, cv2.LINE_AA)
        name = f"{k:02d}_{stem}_{limb}.jpg"; imwrite(os.path.join(out, name), np.vstack([head, canvas])); cards.append((name, l1, l2, l3))
        print(k, name, grade, f"pelvis err {near[2]:.1f}" if near else "no feasible pelvis", "| rec", f"{rec['limb']}->{rec['hold']}" if rec else None)
    items = "\n".join(f'<figure><figcaption>{html.escape(l1)}<br><small>{html.escape(l2)}<br>{html.escape(l3)}</small></figcaption><img src="{n}"></figure>' for n, l1, l2, l3 in cards)
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(f"""<!doctype html><meta charset="utf-8"><title>다음 자세 평가 결과</title>
<style>body{{background:#111;color:#eee;font:14px system-ui;margin:16px}}figure{{margin:0 0 28px}}img{{max-width:100%;border:1px solid #333}}figcaption{{margin-bottom:6px}}small{{color:#aaa}}
.legend span{{display:inline-block;padding:2px 8px;margin-right:6px;border:2px solid}}</style>
<h2>다음 자세 평가 결과 — 확정 무브 {len(cards)}개{' (검수됨)' if a.verified else ''}</h2>
<p class="legend"><b>before</b>: 이동 전 실제 프레임. 흰 스켈레톤 = MediaPipe 실제 자세, <b>하늘색 스켈레톤 = 모델이 추천한 다음 자세</b>(REC 홀드로 어느 손발을 보내고 몸을 어디에 두는지).<br>
<b>after</b>: 이동 후 실제 프레임. 흰 = 실제 자세, 하늘색 = 사람이 실제로 한 이동에 대해 모델이 허용하는 자세(실제 골반에 가장 가까운 해). 둘이 겹칠수록 모델이 맞는 것.<br>
<b>model</b>: 벽. 움직인 손발의 후보 홀드를 등급으로 색칠
<span style="border-color:#50c850">safe</span><span style="border-color:#ffc800">marginal</span><span style="border-color:#e60000">impossible</span><span style="border-color:#6e6e6e">unreachable</span>
흰 굵은 윤곽 = 실제로 잡은 홀드 · 하늘색 점 = 허용 골반 영역 · 흰 X = 실제 골반 · 자홍 + = 가장 가까운 허용 골반 · 색 윤곽(빨강 LH, 주황 RH, 파랑 LF, 하늘 RF) = 이동 전 자세의 홀드</p>
{items}""")
    print("gallery:", os.path.join(out, "index.html"))


if __name__ == "__main__": main()
