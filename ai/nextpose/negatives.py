"""Auto-negative test (11/03): from every clean real stance (4 known, not flagged as a data error in stance/lopo/triage.csv), build
stances no climber can hold and check that the judge (LOPO prior) rejects them. Rejected = not (kinematics and end statics >= 1).
  upside_down : hands on the two lowest route holds, feet on the two highest
  over_reach  : one hand moved to the route hold farthest from the other three contacts (only if > 1.1 x height away)
  full_cross  : hands swapped and feet swapped (LH<->RH, LF<->RF) when both pairs are >= 40 cm apart sideways
  one_hand    : only the higher hand on its hold, the other three limbs off (no feet, no second hand)
These are sanity checks of the hard constraints and of statics, not a precision estimate (that needs label_moves.py labels).
usage: negatives.py <analysis_dir>     writes stance/negatives.csv, stance/negatives_summary.txt
"""
import sys, os, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
import pose_prior as PP


def main():
    A = sys.argv[1]; S.GRID["static_samples"] = 10
    body, holds = PP.load_all(A)
    stances = [r for r in csv.DictReader(open(os.path.join(A, "stance", "corpus_stances.csv"), encoding="utf-8-sig")) if r["known"] == "4"]
    bad = {int(r["no"]) for r in csv.DictReader(open(os.path.join(A, "stance", "lopo", "triage.csv"), encoding="utf-8")) if r["kind"] == "stance" and r["category"][0] in "ABC"}
    lopo, rows = {}, []
    for k, r in enumerate(stances, 1):
        if k in bad: continue
        g = r["problem"]; H = holds(g); b = body[r["person"]]; co = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), H)
        if g not in lopo: lopo[g] = PP.fit_prior([x for x in stances if x["problem"] != g], body, holds, g)[0]
        S.PRIOR = lopo[g]
        st = {l: r[l] for l in S.LIMBS}; route = [h for h, d in H.items() if d["route"]]
        xy = lambda h: np.array([H[h]["x"], H[h]["y"]])
        neg = {}
        lo = sorted(route, key=lambda h: H[h]["y"])
        if len(lo) >= 4: neg["upside_down"] = dict(LH=lo[0], RH=lo[1], LF=lo[-1], RF=lo[-2])
        hand = "LH" if H[st["LH"]]["y"] >= H[st["RH"]]["y"] else "RH"
        others = [xy(st[l]) for l in S.LIMBS if l != hand]
        far = max(route, key=lambda h: min(np.linalg.norm(xy(h) - o) for o in others))
        if min(np.linalg.norm(xy(far) - o) for o in others) > 1.1 * b["height"]: neg["over_reach"] = {**st, hand: far}
        if abs(H[st["LH"]]["x"] - H[st["RH"]]["x"]) >= 40 and abs(H[st["LF"]]["x"] - H[st["RF"]]["x"]) >= 40:
            neg["full_cross"] = dict(LH=st["RH"], RH=st["LH"], LF=st["RF"], RF=st["LF"])
        neg["one_hand"] = {l: (st[l] if l == hand else None) for l in S.LIMBS}
        for kind, ns in neg.items():
            pts = [(H[h]["x"], H[h]["y"]) for h in ns.values() if h]
            j = S.judge(ns, H, b, co, S.joints(b, S.make_grid(pts, b)), statics=True)
            rejected = not (j["kin"] and (j["margin"] or 0) >= 1)
            rows.append(dict(stance_no=k, problem=g, kind=kind, stance=" ".join(f"{l}={ns[l] or '-'}" for l in S.LIMBS), kin=j["kin"], margin=j["margin"], rejected=rejected))
        print("stance", k, flush=True)
    with open(os.path.join(A, "stance", "negatives.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = [f"auto-negatives from {len({r['stance_no'] for r in rows})} clean real stances (LOPO prior); rejected = not (kinematics and end statics >= 1)"]
    for kind in ("upside_down", "over_reach", "full_cross", "one_hand"):
        sub = [r for r in rows if r["kind"] == kind]
        if sub: L.append(f"  {kind:12s} rejected {sum(r['rejected'] for r in sub)}/{len(sub)} = {np.mean([r['rejected'] for r in sub]):.0%}"
                         + ("" if all(r["rejected"] for r in sub) else "   accepted: " + ", ".join(f"#{r['stance_no']} {r['problem']} margin {r['margin']}" for r in sub if not r["rejected"])))
    L.append(f"  all          rejected {sum(r['rejected'] for r in rows)}/{len(rows)} = {np.mean([r['rejected'] for r in rows]):.0%}")
    open(os.path.join(A, "stance", "negatives_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": main()
