"""Re-rank the 2-step plans of plan_tree.py under several criteria (no new search) and draw every candidate as a skeleton.
Criteria (all drop the during/3-point test; feasibility gate = both END margins >= 1):
  stability   min(end1, end2)                              (plan_tree's order)
  hands       mean hand CONTACT-point height gain after step 2 (cm; outline point, not hold centre — matters for volumes)
  pelvis      pelvis height gain after step 2 (cm, engine's best-static pelvis)
  hands+stab  hands/height + 0.5 · min(end)/S_MAX          (progress first, stability as a tie-breaker)
usage: plan_rank.py <analysis_dir> <problem> --person P4 --stance LH=..,RH=..,LF=..,RF=.. [--real LH=G16-H07,RH=G16-H08] [--top 14]
reads  stance/<G>/plan/tree.csv, plans.csv     writes rank.txt, rank.csv, d1_grid.jpg, top_<criterion>.jpg
"""
import sys, os, csv, json, argparse, ast
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from show_moves import cm_to_px, skeleton_cm, draw_model_skel, GRADE_BGR, WHITE, CYAN, MAG

imread = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
imwrite = lambda p, im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(p)
GREY = (150, 150, 150)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("problem"); ap.add_argument("--person", required=True); ap.add_argument("--stance", required=True)
    ap.add_argument("--real", default=""); ap.add_argument("--top", type=int, default=14); a = ap.parse_args(); A, g = a.analysis_dir, a.problem
    out = os.path.join(A, "stance", g, "plan"); S.GRID["static_samples"] = 10
    hm = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); H = S.load_holds(hm); co = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), H)
    cl = next(r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig")) if list(r.values())[0] == a.person)
    body = S.body_row(cl); height = body["height"]
    start = {l: None for l in S.LIMBS}; start.update(dict(kv.split("=") for kv in a.stance.split(","))); real = [kv.split("=") for kv in a.real.split(",") if kv]
    tree = {r["id"]: r for r in csv.DictReader(open(os.path.join(out, "tree.csv"), encoding="utf-8-sig"))}; plans = list(csv.DictReader(open(os.path.join(out, "plans.csv"), encoding="utf-8-sig")))
    for r in tree.values():
        r["end"] = float(r["margin_end"] or 0); r["pel"] = ast.literal_eval(r["pelvis"]) if r["pelvis"] else None; r["hands_up"] = float(r["hands_up"])
    stance_of = lambda rid: ({**start, tree[rid]["limb"]: tree[rid]["hold"]} if tree[rid]["depth"] == "1" else {**stance_of(tree[rid]["parent"]), tree[rid]["limb"]: tree[rid]["hold"]})
    Jcache = {}

    def pelvis(rid):
        """engine's best-static pelvis, else the middle kinematically feasible one"""
        st = start if rid is None else stance_of(rid); r = None if rid is None else tree[rid]
        if r and r["pel"]: return (r["pel"][0], r["pel"][1]), r["pel"][2]
        key = tuple(st[l] for l in S.LIMBS)
        if key not in Jcache: Jcache[key] = S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in st.values() if h], body))
        J = Jcache[key]; idx = np.flatnonzero(S.feasible(st, H, body, J))
        if not len(idx): return None   # unreachable stance: nothing to draw
        i = idx[len(idx) // 2]; return (float(J["hip"][i, 0]), float(J["hip"][i, 1])), float(J["lean"][i])

    st0 = S.judge(start, H, body, co, Jcache.setdefault(tuple(start[l] for l in S.LIMBS), S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in start.values()], body))))
    p0 = (st0["pelvis"][0], st0["pelvis"][1]) if st0["pelvis"] else pelvis(None)[0]; l0 = st0["pelvis"][2] if st0["pelvis"] else pelvis(None)[1]

    def hands_contact_y(rid):
        """mean height of the two hand CONTACT points (nearest outline point, not the hold's centre: a hand on the lower edge of a big volume is not high)"""
        st = start if rid is None else stance_of(rid); pe, le = (p0, l0) if rid is None else pelvis(rid); pts = skeleton_cm(body, pe, le, st, H, co)
        return float(np.mean([pts[l + "_end"][1] for l in ("LH", "RH")]))
    hy0 = hands_contact_y(None)
    # ---- scores
    for p in plans:
        r1, r2 = tree[p["step1"]], tree[p["step2"]]; p["gate"] = int(r1["end"] >= 1 and r2["end"] >= 1); p["stab"] = min(r1["end"], r2["end"]); p["hands_center"] = r2["hands_up"]
        p["hands"] = round(hands_contact_y(p["step2"]) - hy0, 1)   # contact-point height gain
        p["pelvis"] = round(pelvis(p["step2"])[0][1] - p0[1], 1); p["hands+stab"] = round(p["hands"] / height + 0.5 * p["stab"] / S.S_MAX, 4)
    crit = ["stability", "hands", "pelvis", "hands+stab"]; key = {"stability": "stab", "hands": "hands", "pelvis": "pelvis", "hands+stab": "hands+stab"}
    real_plan = None
    if len(real) == 2:
        real_plan = next((p for p in plans if tree[p["step1"]]["limb"] == real[0][0] and tree[p["step1"]]["hold"] == real[0][1] and tree[p["step2"]]["limb"] == real[1][0] and tree[p["step2"]]["hold"] == real[1][1]), None)
    d1 = sorted([r for r in tree.values() if r["depth"] == "1"], key=lambda r: -r["end"]); real1 = next((r for r in d1 if real and r["limb"] == real[0][0] and r["hold"] == real[0][1]), None)
    L = [f"plans {len(plans)} | feasibility gate (both END margins >= 1, during ignored): {sum(p['gate'] for p in plans)} pass | real plan: {real_plan['plan'] if real_plan else 'n/a'}"]
    L.append(f"{'criterion':12s} {'real 2-step rank (gated)':>26s} {'(ungated)':>10s} {'real step-1 rank (gated, by same criterion on step 1)':>52s}")
    orders = {}
    for c in crit:
        k = key[c]; gated = sorted([p for p in plans if p["gate"]], key=lambda p: -p[k]); ungated = sorted(plans, key=lambda p: -p[k]); orders[c] = gated
        rg = (gated.index(real_plan) + 1) if real_plan in gated else None; ru = (ungated.index(real_plan) + 1) if real_plan else None
        # step-1 rank: same idea on depth 1 (gate end >= 1)
        d1k = {"stability": lambda r: r["end"], "hands": lambda r: hands_contact_y(r["id"]) - hy0, "pelvis": lambda r: pelvis(r["id"])[0][1] - p0[1], "hands+stab": lambda r: (hands_contact_y(r["id"]) - hy0) / height + 0.5 * r["end"] / S.S_MAX}[c]
        g1 = sorted([r for r in d1 if r["end"] >= 1], key=lambda r: -d1k(r)); r1 = (g1.index(real1) + 1) if real1 in g1 else None
        L.append(f"{c:12s} {str(rg) + '/' + str(len(gated)):>26s} {str(ru) + '/' + str(len(ungated)):>10s} {str(r1) + '/' + str(len(g1)):>52s}")
    for c in crit:
        L.append(f"\ntop {a.top} by {c}:")
        L += [f"  {i:2d}. {p['plan']:28s} ends {p['end1']}/{p['end2']}  hands +{p['hands']:.0f}cm  pelvis {p['pelvis']:+.0f}cm" + ("  ★real" if p is real_plan else "") for i, p in enumerate(orders[c][: a.top], 1)]
    if real_plan: L.append(f"\nreal plan: ends {real_plan['end1']}/{real_plan['end2']}  hands +{real_plan['hands']:.0f}cm  pelvis {real_plan['pelvis']:+.0f}cm")
    open(os.path.join(out, "rank.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    with open(os.path.join(out, "rank.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(plans[0])); w.writeheader(); w.writerows(plans)
    # ---- skeleton tiles
    wall = imread(os.path.join(A, "inventory", "groups", g + "_wall.jpg")); px = np.vstack([h["poly_px"] for h in H.values() if h["route"]])
    x0, y0, x1, y1 = max(0, int(px[:, 0].min() - 120)), max(0, int(px[:, 1].min() - 160)), min(wall.shape[1], int(px[:, 0].max() + 120)), min(wall.shape[0], int(px[:, 1].max() + 80))
    k = 520 / (y1 - y0); to_img = lambda q: (np.asarray(cm_to_px(q[0], q[1], hm), float) - [x0, y0]) * k
    base = cv2.resize(wall[y0:y1, x0:x1], None, fx=k, fy=k)
    for h, d in H.items():
        if d["route"]:
            pp = ((d["poly_px"] - [x0, y0]) * k).astype(np.int32); cv2.polylines(base, [pp], True, (200, 200, 200), 1)
            cv2.putText(base, h.split("-")[-1], tuple(pp.min(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
    pts0 = skeleton_cm(body, p0, l0, start, H, co)

    def tile(title, steps, color_title=WHITE):
        """steps: list of (stance, pelvis, lean, colour) drawn in order; the start stance is always drawn grey"""
        im = base.copy(); draw_model_skel(im, pts0, to_img, GREY, 2)
        for st, pe, le, col in steps: draw_model_skel(im, skeleton_cm(body, pe, le, st, H, co), to_img, col, 3)
        head = np.full((44, im.shape[1], 3), 25, np.uint8)
        for i, t in enumerate(title.split("\n")): cv2.putText(head, t, (6, 17 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color_title, 1, cv2.LINE_AA)
        return np.vstack([head, im])

    def grid(tiles, cols=5):
        while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
        return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])

    tiles = []
    for r in d1:
        if r["grade"] == "unreachable" or pelvis(r["id"]) is None: continue
        pe, le = pelvis(r["id"]); col = GRADE_BGR["safe"] if r["end"] >= 1.2 else GRADE_BGR["marginal"] if r["end"] >= 1 else GRADE_BGR["impossible"]
        tiles.append(tile(f"{r['id']} {r['limb']}->{r['hold'].split('-')[-1]}  end {r['end']:.2f}  hands {hands_contact_y(r['id']) - hy0:+.0f}cm" + ("  *REAL" if r is real1 else "") + f"\ngrey=start  cyan=after step 1  (colour of title = end grade)", [(stance_of(r["id"]), pe, le, CYAN)], col))
    imwrite(os.path.join(out, "d1_grid.jpg"), grid(tiles)); print("wrote d1_grid.jpg", len(tiles), "tiles")
    for c in ("hands+stab", "pelvis", "stability"):
        sel = orders[c][: a.top]
        if real_plan and real_plan not in sel: sel = sel + [real_plan]
        tiles = []
        for i, p in enumerate(sel, 1):
            s1, s2 = stance_of(p["step1"]), stance_of(p["step2"]); (pe1, le1), (pe2, le2) = pelvis(p["step1"]), pelvis(p["step2"])
            rk = orders[c].index(p) + 1 if p in orders[c] else "-"
            tiles.append(tile(f"#{rk} {p['plan']}" + ("  *REAL" if p is real_plan else "") + f"\nends {p['end1']}/{p['end2']}  hands {p['hands']:+.0f}  pelvis {p['pelvis']:+.0f}cm   cyan=step1 magenta=step2",
                              [(s1, pe1, le1, CYAN), (s2, pe2, le2, MAG)], WHITE if p is not real_plan else (0, 255, 255)))
        imwrite(os.path.join(out, f"top_{c.replace('+', '_')}.jpg"), grid(tiles)); print(f"wrote top_{c.replace('+', '_')}.jpg", len(tiles), "tiles")


if __name__ == "__main__": main()
