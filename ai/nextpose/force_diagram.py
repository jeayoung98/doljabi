"""Show WHY the judge accepts a stance: the pelvis it chose, each limb's contact point and outline normal, the in-plane force and
wall-normal force the LP assigned (kgf and × body weight), joint-torque use, the COM, and the margin. For arguing with a climber
about which assumption is wrong.
usage: force_diagram.py <analysis_dir> <problem> --person P4 --stances "LH=G16-H13 RH=G16-H14 LF=G16-H16 RF=G16-H15;..." [--labels 06,23]
       --labels picks rows of stance/<G>/plan/label/labels.csv by `no`.   writes stance/<G>/plan/label/force/<tag>.jpg + index.html
"""
import sys, os, csv, json, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from show_moves import cm_to_px, skeleton_cm, draw_model_skel, WHITE, CYAN

imread = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
imwrite = lambda p, im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(p)
COL = {"LH": (0, 0, 255), "RH": (0, 140, 255), "LF": (255, 100, 0), "RF": (255, 220, 0), "S": (180, 180, 180)}
PX_PER_BW = 90.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("problem"); ap.add_argument("--person", required=True); ap.add_argument("--stances", default=""); ap.add_argument("--labels", default="")
    a = ap.parse_args(); A, g = a.analysis_dir, a.problem; out = os.path.join(A, "stance", g, "plan", "label", "force"); os.makedirs(out, exist_ok=True); S.GRID["static_samples"] = 10
    hm = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); H = S.load_holds(hm); co = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), H)
    cl = next(r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig")) if list(r.values())[0] == a.person); body = S.body_row(cl); W = body["weight"]
    items = []
    for s in [x for x in a.stances.split(";") if x.strip()]: items.append((s.strip().replace(" ", "_").replace("=", ""), dict(kv.split("=") for kv in s.split())))
    if a.labels:
        lab = {r["no"]: r for r in csv.DictReader(open(os.path.join(A, "stance", g, "plan", "label", "labels.csv"), encoding="utf-8-sig"))}
        for no in a.labels.split(","): items.append(("label" + no, {k: (None if v == "-" else v) for k, v in (kv.split("=") for kv in lab[no]["stance"].split())}))
    wall = imread(os.path.join(A, "inventory", "groups", g + "_wall.jpg")); px = np.vstack([h["poly_px"] for h in H.values() if h["route"]])
    x0, y0, x1, y1 = max(0, int(px[:, 0].min() - 120)), max(0, int(px[:, 1].min() - 160)), min(wall.shape[1], int(px[:, 0].max() + 120)), min(wall.shape[0], int(px[:, 1].max() + 80))
    k = 1000 / (y1 - y0); to_img = lambda q: (np.asarray(cm_to_px(q[0], q[1], hm), float) - [x0, y0]) * k; cmpx = k * 1.0 / hm["scale"]["cm_per_px_at_ref"]   # px per cm (approx, at y_ref)
    html = ["<html><head><meta charset='utf-8'><style>body{background:#111;color:#ddd;font-family:sans-serif} img{max-width:100%} pre{font-size:12px}</style></head><body>"]
    for tag, st in items:
        J = S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in st.values() if h], body)); r = S.judge(st, H, body, co, J)
        if not r["kin"]: print(tag, "unreachable"); continue
        pe, le = (r["pelvis"][0], r["pelvis"][1]), r["pelvis"][2]
        Jn = S.joints(body, dict(x=np.array([pe[0]]), y=np.array([pe[1]]), lean=np.array([le]))); Ji = {kk: v[0] for kk, v in Jn.items() if kk != "lean"}
        cs = S.contacts_of(st, H, co, Ji, S.geom_of(body, Jn, 0, st, H), body); com = S.com(body, Ji, st, H)
        if any(not st.get(f) for f in ("LF", "RF")): cs.append((float(Ji["hip"][0]), float(Ji["hip"][1] - S.SMEAR["drop"] * body["leg"]), 90, 0, 0, "S", 0.0, None, None, None))
        margin, forces = S.static_margin(cs, com, W, 0.0, detail=True)
        im = cv2.resize(wall[y0:y1, x0:x1], None, fx=k, fy=k)
        for h, d in H.items():
            if d["route"]:
                pp = ((d["poly_px"] - [x0, y0]) * k).astype(np.int32); cv2.polylines(im, [pp], True, (200, 200, 200), 1); cv2.putText(im, h.split("-")[-1], tuple(pp.min(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        draw_model_skel(im, skeleton_cm(body, pe, le, st, H, co), to_img, CYAN, 2)
        limbs = [l for l in S.LIMBS if st.get(l)] + (["S"] if len(forces) > len([l for l in S.LIMBS if st.get(l)]) else [])
        lines = [f"{tag}  margin {margin:.2f} x BW   pelvis ({pe[0]:.0f},{pe[1]:.0f}) lean {le:.0f}   COM z {com[2]:.0f} cm   overhang {S.WALL['overhang_deg']:.0f} deg"]
        for l, (x, y, fx, fy, fz, kind, nrm, tq) in zip(limbs, forces):
            p = to_img((x, y)); q = to_img((x + fx / W * PX_PER_BW / cmpx, y + fy / W * PX_PER_BW / cmpx)); c = COL[l]
            cv2.circle(im, tuple(p.astype(int)), 7, c, -1)
            if nrm is not None: cv2.line(im, tuple(p.astype(int)), tuple((p + np.array([nrm[0], -nrm[1]]) * 28).astype(int)), WHITE, 2)   # outline normal (white tick)
            if np.hypot(fx, fy) > 1: cv2.arrowedLine(im, tuple(p.astype(int)), tuple(q.astype(int)), c, 3, cv2.LINE_AA, tipLength=0.15)
            if abs(fz) > 1: cv2.circle(im, tuple(p.astype(int)), int(8 + abs(fz) / W * 40), c, 2); cv2.putText(im, ("out " if fz > 0 else "in ") + f"{abs(fz) / W:.2f}", (int(p[0]) + 10, int(p[1]) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
            hold = st.get(l, "wall"); typ = co[hold]["type"] if hold in co else ("foot" if l[1] == "F" else "smear")
            ang = np.degrees(np.arctan2(fy, fx)) % 360 if np.hypot(fx, fy) > 1 else float("nan")
            lines.append(f"{l}: {hold.split('-')[-1] if hold != 'wall' else 'wall'} ({typ})  in-plane {np.hypot(fx, fy) / W:.2f} BW @ {ang:.0f} deg   normal {'out' if fz > 0 else 'in'} {abs(fz) / W:.2f} BW"
                         + (f"   torque use root {tq[0][0]:.0%}/{tq[0][1]:.0%} mid {tq[1][0]:.0%}/{tq[1][1]:.0%}" if tq else "") + (f"   outline normal {np.degrees(np.arctan2(nrm[1], nrm[0])) % 360:.0f} deg" if nrm is not None else ""))
        cv2.drawMarker(im, tuple(to_img(com[:2]).astype(int)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 24, 3)
        head = np.full((26 + 20 * len(lines), im.shape[1], 3), 25, np.uint8)
        for i, t in enumerate(lines): cv2.putText(head, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE if i else (0, 255, 255), 1, cv2.LINE_AA)
        imwrite(os.path.join(out, tag + ".jpg"), np.vstack([head, im])); html.append(f"<h3>{tag}</h3><pre>" + "\n".join(lines) + f"</pre><img src='{tag}.jpg'>"); print("\n".join(lines) + "\n")
    html.append("<p>dot = contact point, white tick = outline normal, arrow = in-plane force (90 px = 1 BW), circle = wall-normal force (in = pulls body to the wall), yellow X = COM, cyan = skeleton at the judge's pelvis</p></body></html>")
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write("\n".join(html)); print("wrote", out)


if __name__ == "__main__": main()
