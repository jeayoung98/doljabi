"""Two-step look-ahead from one stance: every one-limb move (depth 1), and from each reachable end stance every one-limb move
again (depth 2). Every candidate is kept and graded; nothing is pruned except moves that undo the previous one (flagged).
Grades per move: end = statics of the new stance, during = statics with the moving limb in the air (see HANDOVER §7-9: the
during test fails for quick one-hand moves because of yaw torque, so plans are ranked by the END margins and during is a flag).
usage: plan_tree.py <analysis_dir> <problem> --person P4 --stance LH=G16-H10,RH=G16-H14,LF=G16-H16,RF=G16-H15
                    [--real LH=G16-H07,RH=G16-H08]   (the real sequence, in order, to locate in the tree)
writes stance/<G>/plan/tree.csv, plans.csv, summary.txt, overview.jpg, d1_<k>.jpg, index.html
"""
import sys, os, csv, json, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from show_moves import cm_to_px, skeleton_cm, draw_model_skel, GRADE_BGR, WHITE, CYAN

imread = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
imwrite = lambda p, im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(p)
OK = ("safe", "marginal")


def node_search(stance, H, body, co):
    J = S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in stance.values() if h], body))
    reach = S.reach_sets(stance, H, body, J, False)
    return S.search_moves(stance, H, body, co, J, reach), J


def pelvis_of(r, stance, H, body, J):
    """pelvis to draw: the engine's best static sample, else the middle feasible pelvis"""
    if r and r.get("pelvis"): return (r["pelvis"][0], r["pelvis"][1]), r["pelvis"][2]
    idx = np.flatnonzero(S.feasible(stance, H, body, J)); i = idx[len(idx) // 2]
    return (float(J["hip"][i, 0]), float(J["hip"][i, 1])), float(J["lean"][i])


def hands_y(stance, H): return float(np.mean([H[stance[l]]["y"] for l in ("LH", "RH") if stance.get(l)]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("problem"); ap.add_argument("--person", required=True); ap.add_argument("--stance", required=True)
    ap.add_argument("--real", default=""); ap.add_argument("--out"); a = ap.parse_args(); A, g = a.analysis_dir, a.problem
    out = a.out or os.path.join(A, "stance", g, "plan"); os.makedirs(out, exist_ok=True); S.GRID["static_samples"] = 10
    hm = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); H = S.load_holds(hm); co = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), H)
    cl = next(r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig")) if list(r.values())[0] == a.person)
    body = S.body_row(cl)
    start = {l: None for l in S.LIMBS}; start.update(dict(kv.split("=") for kv in a.stance.split(","))); real = [kv.split("=") for kv in a.real.split(",") if kv]
    print(f"[start] {start} | body arm {body['arm']:.0f} leg {body['leg']:.0f} torso {body['torso']:.0f}")
    # ---- depth 1
    rows1, J0 = node_search(start, H, body, co); st0 = S.judge(start, H, body, co, J0); y0 = hands_y(start, H)
    tree, plans = [], []
    for k, r in enumerate(sorted(rows1, key=lambda r: -(r["margin_end"] or 0)), 1):
        s1 = {**start, r["limb"]: r["hold"]}; r.update(id=f"d1_{k:02d}", depth=1, parent="", undo=False, hands_up=round(hands_y(s1, H) - y0, 1)); tree.append(r)
    print(f"[depth 1] {len(rows1)} candidates: " + ", ".join(f"{g_}={sum(r['grade'] == g_ for r in rows1)}" for g_ in ("safe", "marginal", "impossible", "unreachable")))
    # ---- depth 2 from every kinematically reachable end stance
    d1 = [r for r in tree if r["kin"]]
    for n, r1 in enumerate(d1, 1):
        s1 = {**start, r1["limb"]: r1["hold"]}; rows2, J1 = node_search(s1, H, body, co); r1["J"] = J1; r1["n_d2"] = len(rows2); r1["n_d2_ok"] = sum(r["grade"] in OK for r in rows2)
        for j, r2 in enumerate(sorted(rows2, key=lambda r: -(r["margin_end"] or 0)), 1):
            s2 = {**s1, r2["limb"]: r2["hold"]}; undo = r2["limb"] == r1["limb"] and r2["hold"] == start[r1["limb"]]
            r2.update(id=f"{r1['id']}_{j:02d}", depth=2, parent=r1["id"], undo=undo, hands_up=round(hands_y(s2, H) - y0, 1)); tree.append(r2)
            if r2["kin"] and not undo:
                plans.append(dict(plan=f"{r1['limb']}→{r1['hold'].split('-')[-1]}  then  {r2['limb']}→{r2['hold'].split('-')[-1]}", step1=r1["id"], step2=r2["id"],
                                  grade1=r1["grade"], grade2=r2["grade"], end1=r1["margin_end"], end2=r2["margin_end"], during1=r1["margin_during"], during2=r2["margin_during"],
                                  ends_ok=int((r1["margin_end"] or 0) >= 1 and (r2["margin_end"] or 0) >= 1), score=round(min(r1["margin_end"] or 0, r2["margin_end"] or 0), 3), hands_up=r2["hands_up"]))
        print(f"  [{n}/{len(d1)}] {r1['id']} {r1['limb']}→{r1['hold'].split('-')[-1]} ({r1['grade']}): depth-2 {len(rows2)} candidates, {r1['n_d2_ok']} graded ok", flush=True)
    plans.sort(key=lambda p: (-p["ends_ok"], -p["score"], -p["hands_up"]))
    # ---- real sequence in the tree
    L = [f"start {a.stance} | depth-1 candidates {len(rows1)} | depth-2 candidates {sum(r['depth'] == 2 for r in tree)} (undo flagged {sum(r['depth'] == 2 and r['undo'] for r in tree)}) | 2-step plans {len(plans)}, both ends >= 1: {sum(p['ends_ok'] for p in plans)}",
         f"grades depth 1: {dict((g_, sum(r['grade'] == g_ for r in rows1)) for g_ in ('safe', 'marginal', 'impossible', 'unreachable'))} | depth 2: {dict((g_, sum(r['grade'] == g_ for r in tree if r['depth'] == 2)) for g_ in ('safe', 'marginal', 'impossible', 'unreachable'))}",
         f"ranking = both END margins >= 1, then min(end1, end2), then hands higher. during (3-point hang) is a flag, not a filter (HANDOVER §7-9)."]
    real_ids = []
    if real:
        l1, h1 = real[0]; r1 = next((r for r in tree if r["depth"] == 1 and r["limb"] == l1 and r["hold"] == h1), None)
        if r1:
            rank1 = sorted([r for r in tree if r["depth"] == 1], key=lambda r: -(r["margin_end"] or 0)).index(r1) + 1; real_ids.append(r1["id"])
            L.append(f"real step 1 {l1}→{h1}: in depth-1 set, grade {r1['grade']}, end {r1['margin_end']} during {r1['margin_during']}, rank by end margin {rank1}/{len(rows1)}")
            if len(real) > 1:
                l2, h2 = real[1]; sib = [r for r in tree if r["parent"] == r1["id"]]; r2 = next((r for r in sib if r["limb"] == l2 and r["hold"] == h2), None)
                if r2:
                    rank2 = sorted(sib, key=lambda r: -(r["margin_end"] or 0)).index(r2) + 1; real_ids.append(r2["id"])
                    pr = next((i for i, p in enumerate(plans, 1) if p["step2"] == r2["id"]), None)
                    L.append(f"real step 2 {l2}→{h2}: in depth-2 set under step 1, grade {r2['grade']}, end {r2['margin_end']} during {r2['margin_during']}, rank among {len(sib)} siblings {rank2}, 2-step plan rank {pr}/{len(plans)}")
                else: L.append(f"real step 2 {l2}→{h2}: NOT in the depth-2 set under step 1 ({len(sib)} siblings)")
        else: L.append(f"real step 1 {l1}→{h1}: NOT in the depth-1 set")
    L.append("top 10 plans:"); L += [f"  {i:2d}. {p['plan']:28s} ends {p['end1']}/{p['end2']}  during {p['during1']}/{p['during2']}  hands +{p['hands_up']}cm" for i, p in enumerate(plans[:10], 1)]
    open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    fields = ["id", "depth", "parent", "limb", "hold", "type", "grade", "margin_end", "margin_during", "hands_up", "undo", "pelvis", "stance"]
    with open(os.path.join(out, "tree.csv"), "w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(tree)
    with open(os.path.join(out, "plans.csv"), "w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, fieldnames=list(plans[0])); w.writeheader(); w.writerows(plans)
    # ---- pictures: wall crop around the route holds
    wall = imread(os.path.join(A, "inventory", "groups", g + "_wall.jpg")); px = np.vstack([h["poly_px"] for h in H.values() if h["route"]])
    x0, y0_, x1, y1 = int(px[:, 0].min() - 120), int(px[:, 1].min() - 160), int(px[:, 0].max() + 120), int(px[:, 1].max() + 80)
    x0, y0_ = max(0, x0), max(0, y0_); x1, y1 = min(wall.shape[1], x1), min(wall.shape[0], y1); k = min(1.0, 1000 / (y1 - y0_))
    to_img = lambda q: (np.asarray(cm_to_px(q[0], q[1], hm), float) - [x0, y0_]) * k
    hold_px = {h: to_img((H[h]["x"], H[h]["y"])) for h in H}

    def base():
        im = cv2.resize(wall[y0_:y1, x0:x1], None, fx=k, fy=k)
        for h, d in H.items():
            if d["route"]:
                pp = ((d["poly_px"] - [x0, y0_]) * k).astype(np.int32); cv2.polylines(im, [pp], True, (200, 200, 200), 1)
                cv2.putText(im, h.split("-")[-1], tuple(pp.min(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        return im

    def arrows(im, stance, rows, pts, highlight=()):
        for r in sorted(rows, key=lambda r: r["grade"] in OK):   # ok ones drawn last (on top)
            if not r["kin"]: continue
            p0 = tuple(int(v) for v in to_img(pts[r["limb"] + "_end"])); p1 = hold_px[r["hold"]]; d = p1 - np.array(p0, float); n = np.linalg.norm(d)
            if n < 1: continue
            p1 = tuple(int(v) for v in p1 - d / n * 14); col = GRADE_BGR[r["grade"]]; th = 3 if r["id"] in highlight else 2
            cv2.arrowedLine(im, p0, p1, col, th, cv2.LINE_AA, tipLength=0.08)
            cv2.putText(im, f"{r['limb']} {r['margin_end']:.1f}" + ("" if (r["margin_during"] or 0) >= 1 else "*"), (p1[0] + 4, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    def legend(im, title):
        cv2.rectangle(im, (0, 0), (im.shape[1], 58), (25, 25, 25), -1); cv2.putText(im, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
        x = 8
        for name, col in (("safe", GRADE_BGR["safe"]), ("marginal", GRADE_BGR["marginal"]), ("impossible(during)", GRADE_BGR["impossible"])):
            cv2.putText(im, name, (x, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA); x += 150 + 60 * (name == "impossible(during)")
        cv2.putText(im, "label = limb, END margin (xBW); * = 3-point hang during the move < 1   white = current stance, cyan = stance after step 1", (x + 10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        return im

    ov = base(); p0, l0 = pelvis_of(st0, start, H, body, J0); pts0 = skeleton_cm(body, p0, l0, start, H, co); draw_model_skel(ov, pts0, to_img, WHITE, 3)
    arrows(ov, start, [r for r in tree if r["depth"] == 1], pts0, highlight=real_ids); imwrite(os.path.join(out, "overview.jpg"), legend(ov, f"{g} start {a.stance}: all depth-1 candidates"))
    html = [f"<html><head><meta charset='utf-8'><title>{g} 2-step plan</title><style>body{{background:#111;color:#ddd;font-family:sans-serif}} img{{max-width:100%}} table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #444;padding:2px 6px}} .ok{{color:#5c5}} .bad{{color:#e55}} details{{margin:6px 0}}</style></head><body>",
            f"<h2>{g} — 시작 자세 {a.stance}</h2><pre>" + "\n".join(L) + "</pre><h3>1수 후보 전체 (overview.jpg)</h3><img src='overview.jpg'>", "<h3>1수 후보마다 2수 후보 전체</h3>"]
    for r1 in d1:
        s1 = {**start, r1["limb"]: r1["hold"]}; im = base(); draw_model_skel(im, pts0, to_img, (140, 140, 140), 2)
        p1, l1_ = pelvis_of(r1, s1, H, body, r1["J"]); pts1 = skeleton_cm(body, p1, l1_, s1, H, co); draw_model_skel(im, pts1, to_img, CYAN, 3)
        kids = [r for r in tree if r["parent"] == r1["id"] and not r["undo"]]; arrows(im, s1, kids, pts1, highlight=real_ids)
        name = f"{r1['id']}.jpg"; imwrite(os.path.join(out, name), legend(im, f"step 1: {r1['limb']} -> {r1['hold']} ({r1['grade']}, end {r1['margin_end']} during {r1['margin_during']})  |  step-2 candidates {len(kids)}"))
        cls = "ok" if r1["grade"] in OK else "bad"; mark = " ★실제" if r1["id"] in real_ids else ""
        html.append(f"<details{' open' if r1['id'] in real_ids else ''}><summary class='{cls}'>{r1['id']} {r1['limb']}→{r1['hold']} {r1['grade']} end {r1['margin_end']} during {r1['margin_during']} hands +{r1['hands_up']}cm — 2수 {len(kids)}개 (ok {r1['n_d2_ok']}){mark}</summary><img src='{name}'><table><tr><th>id</th><th>2수</th><th>grade</th><th>end</th><th>during</th><th>hands</th></tr>")
        for r2 in kids: html.append(f"<tr class='{'ok' if r2['grade'] in OK else 'bad'}'><td>{r2['id']}</td><td>{r2['limb']}→{r2['hold']}{' ★실제' if r2['id'] in real_ids else ''}</td><td>{r2['grade']}</td><td>{r2['margin_end']}</td><td>{r2['margin_during']}</td><td>+{r2['hands_up']}</td></tr>")
        html.append("</table></details>")
    html.append("<h3>2수 계획 순위 (plans.csv)</h3><table><tr><th>#</th><th>plan</th><th>end1/end2</th><th>during1/during2</th><th>hands</th></tr>")
    html += [f"<tr class='{'ok' if p['ends_ok'] else 'bad'}'><td>{i}</td><td>{p['plan']}{' ★실제' if real_ids and p['step2'] == real_ids[-1] and len(real_ids) == 2 else ''}</td><td>{p['end1']}/{p['end2']}</td><td>{p['during1']}/{p['during2']}</td><td>+{p['hands_up']}</td></tr>" for i, p in enumerate(plans, 1)]
    html.append("</table></body></html>"); open(os.path.join(out, "index.html"), "w", encoding="utf-8").write("\n".join(html)); print("wrote", out)


if __name__ == "__main__": main()
