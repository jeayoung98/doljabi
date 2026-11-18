"""Leave-one-problem-out check of the pose prior (11/03). pose_prior.json was fitted on the same 64 real stances the engine is
scored on, so every "real pose is among the candidates" number so far is in-sample. Here the prior for problem G is refitted on
the stances of every OTHER problem, then G's real moves and real stances are scored with it.

Prior modes, all scored the same way:
  stored = tools/eval/pose_prior.json as the engine uses it now (v4, in-sample)
  all    = refitted on all 64 stances with today's body values (in-sample)
  lopo   = refitted without the held-out problem (out-of-sample)  <- the honest number
  none   = no prior (old "least stretched" heuristic)

"Same pose" (decided 11/03): same hold for all four limbs AND the pelvis the engine hands over (judge()["pelvis"], the most
natural pelvis that holds) within TOL_CM of the real pelvis; lean is reported but not required (MediaPipe lean is noisy).
Move level  (corpus_moves full=1): is the real one-limb move among the candidates graded safe/marginal, is its handed-over pelvis
            near the real one, where does it rank by margin, how many candidates pass.
Stance level (corpus_stances known=4): does the judge accept the real stance, how far is its chosen pelvis from the real one,
            and is the exact real pose (real pelvis + lean) inside the allowed set (kinematics, prior zmax, statics >= 1).
usage: lopo_eval.py <analysis_dir> [--modes stored,all,lopo,none] [--limit N]
writes stance/lopo/{moves,stances}.csv, stance/lopo/summary.txt
ponytail: the calibration constants (FOOT8, torque scale, yaw slack, chosen on the same 16 moves, HANDOVER §7) are still in-sample
"""
import sys, os, csv, json, argparse, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
import pose_prior as PP

TOL_CM = (10.0, 15.0, 20.0)   # pelvis windows reported; 15 cm is the pass line


def ok(g): return g in ("safe", "marginal")


def real_pose_ok(st, H, b, co, x, y, lean):
    """exact real pose: kinematics, prior zmax (if any), statics >= 1"""
    J1 = S.joints(b, dict(x=np.array([x]), y=np.array([y]), lean=np.array([lean])))
    kin = bool(S.feasible(st, H, b, J1)[0])
    zok = (not S.PRIOR) or float(S.pose_z(st, H, b, J1)[1][0]) <= S.PRIOR["zmax"]
    Ji = {k: v[0] for k, v in J1.items() if k != "lean"}
    m = S.static_margin(S.contacts_of(st, H, co, Ji, S.geom_of(b, J1, 0, st, H), b), S.com(b, Ji, st, H), b["weight"])
    return kin, zok, round(float(m), 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--modes", default="stored,all,lopo,none"); ap.add_argument("--limit", type=int)
    a = ap.parse_args(); A = a.analysis_dir; modes = a.modes.split(",")
    S.GRID["static_samples"] = 10   # same as eval_success.py
    body, holds = PP.load_all(A)
    coeffs = {}
    def co_of(g):
        if g not in coeffs: coeffs[g] = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), holds(g))
        return coeffs[g]
    stances = [r for r in csv.DictReader(open(os.path.join(A, "stance", "corpus_stances.csv"), encoding="utf-8-sig")) if r["known"] == "4"]
    moves = [m for m in csv.DictReader(open(os.path.join(A, "stance", "corpus_moves.csv"), encoding="utf-8-sig")) if m["full"] == "1"][: a.limit]
    stored = S.PRIOR
    priors = {"stored": lambda g: stored, "none": lambda g: None}
    full = PP.fit_prior(stances, body, holds, "all known=4")[0]; priors["all"] = lambda g: full
    lopo = {g: PP.fit_prior([r for r in stances if r["problem"] != g], body, holds, f"known=4 without {g}")[0] for g in {r["problem"] for r in stances}}
    priors["lopo"] = lambda g: lopo[g]

    mrows, srows = [], []
    t0 = time.time()
    for n, m in enumerate(moves, 1):
        g, p = m["problem"], m["person"]; H, co, b = holds(g), co_of(g), body[p]
        frm = {l: m[l + "_from"] for l in S.LIMBS}; limb, to = m["limb"], m["hold_to"]; nxt = {**frm, limb: to}
        px, py, ln = float(m["pelvis_x_to"]), float(m["pelvis_y_to"]), float(m["lean_to"])
        J = S.joints(b, S.make_grid([(H[h]["x"], H[h]["y"]) for h in nxt.values()], b))
        reach = S.reach_sets(frm, H, b, J, any_hold=False)   # kinematic only, does not depend on the prior
        for mode in modes:
            S.PRIOR = priors[mode](g)
            mv = S.search_moves(frm, H, b, co, J, reach)
            good = [r for r in mv if ok(r["grade"])]
            tr = next((r for r in mv if r["limb"] == limb and r["hold"] == to), None)
            hit = bool(tr and ok(tr["grade"]))
            pe = le = None
            if tr and tr["pelvis"]:
                pe = round(float(np.hypot(tr["pelvis"][0] - px, tr["pelvis"][1] - py)), 1); le = round(abs(tr["pelvis"][2] - ln), 1)
            score = lambda r: min(r["margin_end"] or 0, r["margin_during"] if r["margin_during"] is not None else 9)
            rank = 1 + sum(score(r) > score(tr) for r in good) if hit else None
            mrows.append(dict(mode=mode, problem=g, video=m["video"], t=m["t_to"], limb=limb, hold_to=to, grade=tr["grade"] if tr else "unreachable",
                              contact_hit=hit, pel_err_cm=pe, lean_err=le, **{f"pose_hit_{int(t)}": hit and pe is not None and pe <= t for t in TOL_CM},
                              rank=rank, n_cands=len(mv), n_ok=len(good)))
        print(f"move {n}/{len(moves)} {time.time() - t0:.0f}s", flush=True)
    for n, r in enumerate(stances, 1):
        g = r["problem"]; H, co, b = holds(g), co_of(g), body[r["person"]]; st = {l: r[l] for l in S.LIMBS}
        x, y, ln = float(r["pelvis_x"]), float(r["pelvis_y"]), float(r["lean"])
        J = S.joints(b, S.make_grid([(H[h]["x"], H[h]["y"]) for h in st.values()], b))
        for mode in modes:
            S.PRIOR = priors[mode](g)
            j = S.judge(st, H, b, co, J)
            pe = le = None
            if j["pelvis"]: pe = round(float(np.hypot(j["pelvis"][0] - x, j["pelvis"][1] - y)), 1); le = round(abs(j["pelvis"][2] - ln), 1)
            kin, zok, m_real = real_pose_ok(st, H, b, co, x, y, ln)
            srows.append(dict(mode=mode, problem=g, video=r["video"], t0=r["t0"], verified=r["verified"], accepted=bool(j["kin"] and (j["margin"] or 0) >= 1),
                              margin=j["margin"], pel_err_cm=pe, lean_err=le, real_kin=kin, real_prior_ok=zok, real_static=m_real,
                              real_pose_ok=kin and zok and m_real >= 1))
    S.PRIOR = stored

    out = os.path.join(A, "stance", "lopo"); os.makedirs(out, exist_ok=True)
    for name, rows in (("moves", mrows), ("stances", srows)):
        with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def pct(xs): xs = list(xs); return f"{100 * np.mean(xs):.0f}% ({sum(xs)}/{len(xs)})" if xs else "n/a"
    def med(xs): xs = [x for x in xs if x is not None]; return f"{np.median(xs):.1f}" if xs else "n/a"
    L = [f"LOPO eval {time.strftime('%Y-%m-%d %H:%M')} | moves {len(moves)} ({len({m['problem'] for m in moves})} problems) | stances {len(stances)} ({len({r['problem'] for r in stances})} problems)",
         f"same pose = same 4 holds + handed-over pelvis within {TOL_CM[1]:.0f} cm of the real pelvis (also shown at {TOL_CM[0]:.0f}/{TOL_CM[2]:.0f} cm)", ""]
    for mode in modes:
        M = [r for r in mrows if r["mode"] == mode]; T = [r for r in srows if r["mode"] == mode]
        L += [f"[{mode}] moves: contact recall {pct(r['contact_hit'] for r in M)} | pose recall " + " / ".join(f"≤{int(t)}cm {pct(r[f'pose_hit_{int(t)}'] for r in M)}" for t in TOL_CM),
              f"[{mode}]        handed-over pelvis error median {med(r['pel_err_cm'] for r in M)} cm, lean error median {med(r['lean_err'] for r in M)} deg | rank of real move median {med(r['rank'] for r in M)} | candidates passing median {med(r['n_ok'] for r in M)} of {med(r['n_cands'] for r in M)}",
              f"[{mode}] stances: judge accepts real stance {pct(r['accepted'] for r in T)} | chosen pelvis within 15 cm {pct((r['pel_err_cm'] or 99) <= 15 for r in T)} (median {med(r['pel_err_cm'] for r in T)} cm)"
              f" | exact real pose allowed {pct(r['real_pose_ok'] for r in T)} (kin {pct(r['real_kin'] for r in T)}, prior {pct(r['real_prior_ok'] for r in T)}, static≥1 {pct(r['real_static'] >= 1 for r in T)})", ""]
    open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": main()
