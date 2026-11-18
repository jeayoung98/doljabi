"""Pictures behind the lopo_eval.py numbers (11/03), one card per real move and per real stance, to check them by eye.
  move card  : real frame after the move. White = MediaPipe skeleton. Cyan = the pose the engine hands over for the real move
               (LOPO prior: fitted without this problem). Magenta = same without any prior. Text: grade, pelvis error, rank.
  stance card: real frame of the stance. White = MediaPipe. Orange = engine body placed AT the real pelvis/lean (what "exact real
               pose allowed" judges). Cyan = pelvis the judge picks. Text: which check rejects the real pose, per limb.
usage: review_lopo.py <analysis_dir>     (run lopo_eval.py first)
writes stance/lopo/review/{m,s}_<k>.jpg and stance/lopo/review/index.html
"""
import sys, os, csv, json, html
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
import pose_prior as PP
from review_sheets import COLOR, WORK_W
from stance_corpus import wall_to_video
from show_moves import cm_to_px, skeleton_cm, draw_model_skel, draw_real_skel, frame_at, crop_to, CYAN, WHITE, MAG

ORANGE, RED, GREEN = (0, 140, 255), (60, 60, 230), (80, 200, 80)


def why(st, H, b, co, x, y, lean):
    """reasons the exact real pose is rejected: [(limb, check, value)] + static margin"""
    J = S.joints(b, dict(x=np.array([x]), y=np.array([y]), lean=np.array([lean]))); out = []
    for l, h in st.items():
        if not h: continue
        g = S.limb_geom(b, J, l, H[h]); L = g["L"]; d = g["d"][0] / L
        if d < S.REACH["min"]: out.append((l, "too close", f"d/L {d:.2f} < {S.REACH['min']}"))
        if d > S.REACH["max"]: out.append((l, "out of reach", f"d/L {d:.2f} > {S.REACH['max']}"))
        if not g["side"][0]: out.append((l, "grip side", "no usable grip point from this side"))
        if l[1] == "F":
            if H[h]["y_top"] > J["hip"][0, 1] + S.LIMIT["foot_above_hip"] * b["leg"]: out.append((l, "foot above hip", f"{H[h]['y_top'] - J['hip'][0, 1]:.0f} cm"))
            if g["angle"][0] < S.LIMIT["knee_min"]: out.append((l, "knee angle", f"{g['angle'][0]:.0f} < {S.LIMIT['knee_min']}"))
            if g["flex"][0] > S.LIMIT["hip_flex_max"]: out.append((l, "hip flexion", f"{g['flex'][0]:.0f} > {S.LIMIT['hip_flex_max']}"))
            if g["abd"][0] > S.LIMIT["hip_abd_max"]: out.append((l, "hip abduction", f"{g['abd'][0]:.0f} > {S.LIMIT['hip_abd_max']}"))
            if g["abd"][0] < -S.LIMIT["hip_add_max"]: out.append((l, "hip adduction", f"{-g['abd'][0]:.0f} > {S.LIMIT['hip_add_max']}"))
        else:
            if H[h]["y"] < J["hip"][0, 1] - S.LIMIT["hand_below_hip"] * b["arm"]: out.append((l, "hand below hip", f"{J['hip'][0, 1] - H[h]['y']:.0f} cm"))
            if g["angle"][0] < S.LIMIT["elbow_min"]: out.append((l, "elbow angle", f"{g['angle'][0]:.0f} < {S.LIMIT['elbow_min']}"))
    kin = bool(S.feasible(st, H, b, J)[0])
    if not kin and not out: out.append(("-", "feet above hands", "contact points"))   # the only other rule in feasible()
    Ji = {k: v[0] for k, v in J.items() if k != "lean"}
    m = S.static_margin(S.contacts_of(st, H, co, Ji, S.geom_of(b, J, 0, st, H), b), S.com(b, Ji, st, H), b["weight"])
    return kin, out, float(m)


def card(A, stem, t, H, hm, st, real_pose, poses, lines, ok):
    """frame + real skeleton + model skeletons [(pts, color)] + header"""
    ct = json.load(open(os.path.join(A, "contacts", stem + ".json"), encoding="utf-8")); w2f = wall_to_video(ct, hm, WORK_W)
    cm2f = lambda q: w2f(cm_to_px(q[0], q[1], hm))
    fr, P = frame_at(A, stem, t)
    if fr is None: return None
    for l, h in st.items():
        if h: cv2.polylines(fr, [w2f(H[h]["poly_px"]).astype(np.int32)], True, COLOR[l], 2)
    draw_real_skel(fr, P)
    for pts, col in poses:
        if pts: draw_model_skel(fr, pts, cm2f, col, 3)
    X = cm2f(real_pose[:2]); cv2.drawMarker(fr, tuple(X.astype(int)), WHITE, cv2.MARKER_TILTED_CROSS, 22, 3)
    # data check: corpus pelvis (X) vs MediaPipe hip midpoint in this frame, in torso lengths (MediaPipe 0/1 shoulders, 6/7 hips)
    hip, sh = (P[6] + P[7]) / 2, (P[0] + P[1]) / 2
    off = float(np.linalg.norm(X - hip) / max(np.linalg.norm(sh - hip), 1)) if np.isfinite(hip).all() and np.isfinite(sh).all() else np.nan
    lines = lines + [f"data check: corpus pelvis X vs MediaPipe hips = {off:.2f} torso" + ("  <-- SUSPECT" if not off <= 0.5 else "")]
    img = crop_to(fr, list(P) + [q for h in st.values() if h for q in w2f(H[h]["poly_px"])], "")
    head = np.full((34 * len(lines) + 12, img.shape[1], 3), 25, np.uint8)
    cv2.rectangle(head, (0, 0), (10, head.shape[0]), GREEN if ok else RED, -1)
    for i, s in enumerate(lines): cv2.putText(head, s, (18, 30 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
    return np.vstack([head, img]), off


def main():
    A = sys.argv[1]; S.GRID["static_samples"] = 10; out = os.path.join(A, "stance", "lopo", "review"); os.makedirs(out, exist_ok=True)
    body, holds = PP.load_all(A); hms, cos = {}, {}
    def hm_of(g):
        if g not in hms: hms[g] = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); cos[g] = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), holds(g))
        return hms[g], cos[g]
    stances = [r for r in csv.DictReader(open(os.path.join(A, "stance", "corpus_stances.csv"), encoding="utf-8-sig")) if r["known"] == "4"]
    moves = [m for m in csv.DictReader(open(os.path.join(A, "stance", "corpus_moves.csv"), encoding="utf-8-sig")) if m["full"] == "1"]
    lopo = {g: PP.fit_prior([r for r in stances if r["problem"] != g], body, holds, g)[0] for g in {r["problem"] for r in stances}}
    res = {(r["video"], r["t"], r["limb"], r["mode"]): r for r in csv.DictReader(open(os.path.join(A, "stance", "lopo", "moves.csv"), encoding="utf-8-sig"))}
    stored = S.PRIOR; items = []
    for k, m in enumerate(moves, 1):
        g, stem = m["problem"], m["video"]; H = holds(g); hm, co = hm_of(g); b = body[m["person"]]
        frm = {l: m[l + "_from"] for l in S.LIMBS}; limb, to = m["limb"], m["hold_to"]; nxt = {**frm, limb: to}
        real = np.array([float(m["pelvis_x_to"]), float(m["pelvis_y_to"]), float(m["lean_to"])])
        J = S.joints(b, S.make_grid([(H[h]["x"], H[h]["y"]) for h in nxt.values()], b)); poses = []
        for mode, col in (("none", MAG), ("lopo", CYAN)):
            S.PRIOR = lopo[g] if mode == "lopo" else None; j = S.judge(nxt, H, b, co, J)
            poses.append((skeleton_cm(b, np.array(j["pelvis"][:2]), j["pelvis"][2], nxt, H, co) if j["pelvis"] else None, col))
        r, rn = res[(stem, m["t_to"], limb, "lopo")], res[(stem, m["t_to"], limb, "none")]
        ok = r["pose_hit_15"] == "True"
        lines = [f"MOVE #{k} {g} {stem} t={m['t_to']}s  {limb} -> {to}   {'PASS' if ok else 'FAIL'} (pelvis <= 15 cm)",
                 f"cyan = engine (LOPO prior): grade {r['grade']}, pelvis err {r['pel_err_cm']} cm, lean err {r['lean_err']} deg",
                 f"magenta = no prior: pelvis err {rn['pel_err_cm']} cm | white = real, X = real pelvis",
                 f"real move rank {r['rank']} of {r['n_ok']} passing ({r['n_cands']} candidates)"]
        img = card(A, stem, float(m.get("t_to_mid") or m["t_to"]), H, hm, nxt, real, poses, lines, ok)
        if img is not None: img, off = img; f = f"m_{k:02d}.jpg"; cv2.imwrite(os.path.join(out, f), img, [cv2.IMWRITE_JPEG_QUALITY, 80]); items.append(("m", ok, f, lines, off))
        print("move", k, flush=True)
    for k, r in enumerate(stances, 1):
        g, stem = r["problem"], r["video"]; H = holds(g); hm, co = hm_of(g); b = body[r["person"]]; st = {l: r[l] for l in S.LIMBS}
        real = np.array([float(r["pelvis_x"]), float(r["pelvis_y"]), float(r["lean"])])
        S.PRIOR = lopo[g]
        J = S.joints(b, S.make_grid([(H[h]["x"], H[h]["y"]) for h in st.values()], b)); j = S.judge(st, H, b, co, J)
        kin, reasons, m_real = why(st, H, b, co, *real)
        zok = float(S.pose_z(st, H, b, S.joints(b, dict(x=real[:1], y=real[1:2], lean=real[2:])))[1][0]) <= S.PRIOR["zmax"]
        ok = kin and zok and m_real >= 1
        poses = [(skeleton_cm(b, real[:2], real[2], st, H), ORANGE), (skeleton_cm(b, np.array(j["pelvis"][:2]), j["pelvis"][2], st, H, co) if j["pelvis"] else None, CYAN)]
        pe = f"{np.hypot(j['pelvis'][0] - real[0], j['pelvis'][1] - real[1]):.1f} cm" if j["pelvis"] else "none"
        rs = "; ".join(f"{l} {c} ({v})" for l, c, v in reasons) or "kinematics ok"
        lines = [f"STANCE #{k} {g} {stem} t={r['t0']}-{r['t1']}s  {'verified' if r['verified'] == '1' else 'not verified'}   real pose {'ALLOWED' if ok else 'REJECTED'}",
                 f"orange = engine body at the REAL pelvis: {rs[:110]}",
                 f"static margin at real pose {m_real:.2f} ({'ok' if m_real >= 1 else 'fails'}) | prior {'ok' if zok else 'beyond zmax'}",
                 f"cyan = pelvis the judge picks: {pe} from real | white = real, X = real pelvis"]
        t = (float(r["t0"]) + float(r["t1"])) / 2
        if float(r["t1"]) - float(r["t0"]) > 10: lines[0] += f"  <-- {float(r['t1']) - float(r['t0']):.0f}s long"
        img = card(A, stem, t, H, hm, st, real, poses, lines, ok)
        if img is not None: img, off = img; f = f"s_{k:02d}.jpg"; cv2.imwrite(os.path.join(out, f), img, [cv2.IMWRITE_JPEG_QUALITY, 80]); items.append(("s", ok, f, lines, off))
        if k % 10 == 0: print("stance", k, flush=True)
    S.PRIOR = stored
    summ = open(os.path.join(A, "stance", "lopo", "summary.txt"), encoding="utf-8").read()
    def sec(kind, title):
        its = sorted([i for i in items if i[0] == kind], key=lambda i: i[1])   # failures first
        sus = lambda i: not i[4] <= 0.5   # corpus pelvis more than half a torso off the MediaPipe hips (or no hips)
        bad = [i for i in its if not i[1]]
        return (f"<h2>{title} — 실패 {len(bad)} / {len(its)} (실패가 먼저) · 실패 중 데이터 의심 {sum(map(sus, bad))}, 통과 중 데이터 의심 {sum(sus(i) for i in its if i[1])}</h2><div class=g>" + "".join(
            f"<figure class={'ok' if i[1] else 'bad'}><a href='{i[2]}' target=_blank><img loading=lazy src='{i[2]}'></a><figcaption>{html.escape(i[3][0])}{' · <b>데이터 의심</b>' if sus(i) else ''}</figcaption></figure>" for i in its) + "</div>")
    page = f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>LOPO 눈 확인</title>
<style>body{{margin:0;padding:16px;background:#141416;color:#ececf0;font:14px system-ui,sans-serif}} pre{{white-space:pre-wrap;background:#1f1f23;padding:12px;border-radius:8px;font-size:12px}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}} figure{{margin:0;background:#1f1f23;border-radius:8px;overflow:hidden;border-left:6px solid}}
.ok{{border-color:#50c850}} .bad{{border-color:#e63c3c}} img{{width:100%;display:block}} figcaption{{padding:6px 8px;font-size:12px}}</style>
<h1>LOPO 결과 눈 확인</h1><p>흰색 = 실제(MediaPipe), X = 실제 골반. 무브: 하늘색 = 엔진이 넘기는 자세(LOPO), 자홍 = 사전분포 없음. 자세: 주황 = 실제 골반에 엔진 몸을 놓은 것, 하늘색 = 판정기가 고른 골반. 이미지를 누르면 크게 보임.</p>
<pre>{html.escape(summ)}</pre>{sec('m', '무브 16개: 엔진이 넘긴 자세 vs 실제')}{sec('s', '자세 64개: 실제 골반에서 판정기가 받아주나')}"""
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(page); print("wrote", os.path.join(out, "index.html"), len(items), "cards")


if __name__ == "__main__": main()
