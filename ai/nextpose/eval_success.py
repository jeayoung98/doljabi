"""Evaluate the stance search against the success corpus: for every full one-limb move (4 limbs known before and after),
cut the video at the stance before the move, run the search, and ask
  (1) is the real next hold among the reach candidates of the limb that actually moved,
  (2) does our judge accept the real next stance AT the real pelvis / lean (kinematics, statics, during-move statics),
  (3) how far is the nearest pelvis our model allows for that stance from the real pelvis (cm and % of height), lean error,
  (4) is the real move among the candidates the judge grades safe/marginal, and how many candidates are there.
usage: eval_success.py <analysis_dir> [--limit N]
reads stance/corpus_moves.csv, holdmaps, holds/<G>_coeffs.json, inventory/climbers.csv
writes stance/eval_success.csv, stance/eval_success_summary.txt
"""
import sys, os, csv, json, argparse
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S

TOL_CM, TOL_LEAN = 10.0, 10.0   # "near the real pose" window for the kinematic check


def at(body, x, y, lean):
    return S.joints(body, dict(x=np.array([x], float), y=np.array([y], float), lean=np.array([lean], float)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--limit", type=int); ap.add_argument("--any-hold", action="store_true"); ap.add_argument("--verified", action="store_true", help="only moves whose both stances were reviewed"); a = ap.parse_args(); A = a.analysis_dir
    S.GRID["static_samples"] = 10
    moves = [m for m in csv.DictReader(open(os.path.join(A, "stance", "corpus_moves.csv"), encoding="utf-8-sig")) if m["full"] == "1" and (not a.verified or m.get("verified") == "1")][: a.limit]
    climbers = {list(r.values())[0]: r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig"))}
    holds, coeffs, bodies, rows = {}, {}, {}, []
    for n, m in enumerate(moves, 1):
        g, p = m["problem"], m["person"]
        if g not in holds:
            holds[g] = S.load_holds(json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8"))); coeffs[g] = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), holds[g])
        if p not in bodies: c = climbers[p]; bodies[p] = S.body_row(c)
        H, co, body = holds[g], coeffs[g], bodies[p]
        frm = {l: m[l + "_from"] for l in S.LIMBS}; limb, to = m["limb"], m["hold_to"]; nxt = {**frm, limb: to}
        if any(h not in H for h in list(frm.values()) + [to]): continue
        px, py, ln = float(m["pelvis_x_to"]), float(m["pelvis_y_to"]), float(m["lean_to"]); W = body["weight"]
        # (1) reach candidates from the stance before the move
        J = S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in nxt.values()], body)); reach = S.reach_sets(frm, H, body, J, any_hold=a.any_hold)
        # (2) judge at the real pose
        J1 = at(body, px, py, ln); kin_real = bool(S.feasible(nxt, H, body, J1)[0])
        Jn = S.joints(body, dict(x=np.array([px + dx for dx in np.arange(-TOL_CM, TOL_CM + 1, 5) for dy in range(5) for dl in range(3)], float),
                                 y=np.array([py + dy * 5 - TOL_CM for dx in range(5) for dy in range(5) for dl in range(3)], float),
                                 lean=np.array([ln + (dl - 1) * TOL_LEAN for dx in range(5) for dy in range(5) for dl in range(3)], float)))
        kin_near = bool(S.feasible(nxt, H, body, Jn).any())
        Ji = {k: v[0] for k, v in J1.items() if k != "lean"}; c = S.com(body, Ji, nxt, H)
        st_real = S.static_margin(S.contacts_of(nxt, H, co, Ji, S.geom_of(body, J1, 0, nxt, H), body), c, W)
        pf = float(m["pelvis_x_from"]), float(m["pelvis_y_from"]), float(m["lean_from"]); Jf = at(body, *pf); Jfi = {k: v[0] for k, v in Jf.items() if k != "lean"}
        during = {**frm, limb: None}; st_during = S.static_margin(S.contacts_of(during, H, co, Jfi, S.geom_of(body, Jf, 0, during, H), body), S.com(body, Jfi, during, H), W, S.DYN["yaw"])
        # (3) nearest allowed pelvis for the real next stance
        idx = np.flatnonzero(S.feasible(nxt, H, body, J))
        if len(idx):
            d = np.hypot(J["hip"][idx, 0] - px, J["hip"][idx, 1] - py); k = idx[np.argmin(d)]
            pel_err, lean_err = float(d.min()), float(abs(J["lean"][k] - ln))
        else: pel_err = lean_err = None
        # (4) candidates and the real move's grade
        mv = S.search_moves(frm, H, body, co, J, reach); tr = next((r for r in mv if r["limb"] == limb and r["hold"] == to), None)
        rows.append(dict(video=m["video"], problem=g, person=p, t=m["t_to"], limb=limb, kind="hand" if limb[1] == "H" else "foot", hold_to=to,
                         in_reach=to in reach[limb], kin_real=kin_real, kin_near=kin_near, static_real=round(st_real, 2), static_during=round(st_during, 2),
                         pel_err_cm=None if pel_err is None else round(pel_err, 1), pel_err_pct=None if pel_err is None else round(100 * pel_err / body["height"], 1),
                         lean_err=None if lean_err is None else round(lean_err, 1), real_grade=tr["grade"] if tr else "unreachable",
                         cands=len(mv), cands_ok=sum(r["grade"] in ("safe", "marginal") for r in mv), n_reach_limb=len(reach[limb])))
        if n % 20 == 0: print(n, "/", len(moves))
    tag = "_anyhold" if a.any_hold else ""
    with open(os.path.join(A, "stance", f"eval_success{tag}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def pct(xs): xs = list(xs); return f"{100 * np.mean(xs):.0f}% ({sum(xs)}/{len(xs)})" if xs else "n/a"
    def med(xs): xs = [x for x in xs if x is not None]; return f"median {np.median(xs):.1f} (p90 {np.percentile(xs, 90):.1f})" if xs else "n/a"
    L = [f"full moves evaluated: {len(rows)} from {len({r['video'] for r in rows})} videos | hand {sum(r['kind'] == 'hand' for r in rows)} foot {sum(r['kind'] == 'foot' for r in rows)}"]
    for name, sub in (("all", rows), ("hand", [r for r in rows if r["kind"] == "hand"]), ("foot", [r for r in rows if r["kind"] == "foot"])):
        L += [f"[{name}] (1) real next hold in the limb's reach set: {pct(r['in_reach'] for r in sub)} | reach set size {med(r['n_reach_limb'] for r in sub)}",
              f"[{name}] (2) real next stance accepted at the real pelvis: kinematic {pct(r['kin_real'] for r in sub)} | within ±{TOL_CM:.0f}cm/±{TOL_LEAN:.0f}°: {pct(r['kin_near'] for r in sub)}"
              f" | static >= 1 at real pose: {pct(r['static_real'] >= 1 for r in sub)} | during-move static >= 1: {pct(r['static_during'] >= 1 for r in sub)}",
              f"[{name}] (3) nearest allowed pelvis vs real: {med(r['pel_err_cm'] for r in sub)} cm, {med(r['pel_err_pct'] for r in sub)} % height | lean error {med(r['lean_err'] for r in sub)} deg",
              f"[{name}] (4) real move grade: {dict(Counter(r['real_grade'] for r in sub))} | candidates {med(r['cands'] for r in sub)} | graded ok {med(r['cands_ok'] for r in sub)}"]
    L.append("per problem (n, in_reach, kin_real, static_real>=1): " + ", ".join(
        f"{g}({len(s)}, {sum(r['in_reach'] for r in s)}, {sum(r['kin_real'] for r in s)}, {sum(r['static_real'] >= 1 for r in s)})"
        for g, s in sorted({g: [r for r in rows if r["problem"] == g] for g in {r["problem"] for r in rows}}.items())))
    open(os.path.join(A, "stance", f"eval_success{tag}_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n" + "\n".join(L))


if __name__ == "__main__": main()
