"""Run stance_search over every failure stance in failures/*.json and tabulate: is the real next hold among the candidates,
and how many candidates are there.
usage: batch_failures.py <analysis_dir>
writes stance/batch_failures.csv (one row per attempt) and stance/batch_summary.txt; prints the summary.
Skips attempts without a failure block or without a target hold. Uses the per-problem coefficient files (unknown = jug).
"""
import sys, os, csv, json, glob, time
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S

A = sys.argv[1]; S.GRID["static_samples"] = 10   # statics does not discriminate without coefficients → fewer samples, faster
climbers = {list(r.values())[0]: r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig"))}
holdmaps, coeffs = {}, {}
rows = []
for f in sorted(glob.glob(os.path.join(A, "failures", "*.json"))):
    fa = json.load(open(f, encoding="utf-8")); g, p = fa["problem"], fa["person"]
    if g not in holdmaps:
        holdmaps[g] = S.load_holds(json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")))
        coeffs[g] = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), holdmaps[g])
    holds, co = holdmaps[g], coeffs[g]; cl = climbers[p]
    body = S.body_row(cl)
    for k, att in enumerate(fa["attempts"], 1):
        fl = att.get("failure") or {}; target, hand = fl.get("target"), fl.get("hand")
        if not target or hand in (None, "none") or target not in holds: continue
        stance = {l: None for l in S.LIMBS}; stance.update(fl.get("state") or {})
        known = sum(1 for v in stance.values() if v)
        t0 = time.time()
        pts = [(holds[h]["x"], holds[h]["y"]) for h in stance.values() if h] or [(h["x"], h["y"]) for h in holds.values()]
        J = S.joints(body, S.make_grid(pts, body)); reach = S.reach_sets(stance, holds, body, J, any_hold=False)
        mv = S.search_moves(stance, holds, body, co, J, reach)
        tr = next((r for r in mv if r["limb"] == hand and r["hold"] == target), None)
        rows.append(dict(video=fa["video"], problem=g, person=p, attempt=k, outcome=att["outcome"], known=known, hand=hand, target=target,
                         target_route=holds[target]["route"], target_reach_hand=target in reach[hand], target_reach_any=any(target in v for v in reach.values()),
                         target_grade=tr["grade"] if tr else "unreachable", target_margin=tr["margin_end"] if tr else None,
                         reach_LH=len(reach["LH"]), reach_RH=len(reach["RH"]), reach_LF=len(reach["LF"]), reach_RF=len(reach["RF"]),
                         moves=len(mv), moves_kin=sum(r["kin"] for r in mv), moves_ok=sum(r["grade"] in ("safe", "marginal") for r in mv),
                         route_holds=sum(1 for h in holds.values() if h["route"]), sec=round(time.time() - t0, 1)))
        print(rows[-1])

os.makedirs(os.path.join(A, "stance"), exist_ok=True)
with open(os.path.join(A, "stance", "batch_failures.csv"), "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def pct(xs): return f"{100 * np.mean(xs):.0f}% ({sum(xs)}/{len(xs)})" if len(xs) else "n/a"
def dist(xs): xs = np.array(xs); return f"median {np.median(xs):.0f}, min {xs.min()}, max {xs.max()}" if len(xs) else "n/a"
L = []
L.append(f"attempts judged: {len(rows)} from {len({r['video'] for r in rows})} videos | outcomes {dict(Counter(r['outcome'] for r in rows))}")
L.append(f"limbs known in the failure stance: {dict(sorted(Counter(r['known'] for r in rows).items()))}")
L.append(f"target is a route hold: {pct([r['target_route'] for r in rows])}")
L.append(f"target reachable by the failing hand: {pct([r['target_reach_hand'] for r in rows])} | by any limb: {pct([r['target_reach_any'] for r in rows])}")
L.append(f"target grade (failing hand): {dict(Counter(r['target_grade'] for r in rows))}")
for lo, hi, name in ((3, 4, "known >= 3"), (0, 2, "known <= 2")):
    sub = [r for r in rows if lo <= r["known"] <= hi]
    L.append(f"  [{name}] n={len(sub)} | target reachable by hand {pct([r['target_reach_hand'] for r in sub])} | moves {dist([r['moves'] for r in sub])}")
full = [r for r in rows if r["known"] == 4]
L.append(f"one-limb move candidates per stance: {dist([r['moves'] for r in rows])} | kinematic ok {dist([r['moves_kin'] for r in rows])} | static judged only when all 4 limbs known: n={len(full)}" + (f", static ok {dist([r['moves_ok'] for r in full])}" if full else ""))
L.append("reachable holds per limb: " + " | ".join(f"{l} {dist([r['reach_' + l] for r in rows])}" for l in S.LIMBS))
L.append(f"route holds per problem: {dist([r['route_holds'] for r in rows])} | seconds per stance: {dist([r['sec'] for r in rows])}")
L.append("per problem (n, target reachable by hand, median moves): " + ", ".join(
    f"{g}({len(s)}, {pct([r['target_reach_hand'] for r in s])}, {int(np.median([r['moves'] for r in s]))})"
    for g, s in sorted({g: [r for r in rows if r['problem'] == g] for g in {r['problem'] for r in rows}}.items())))
open(os.path.join(A, "stance", "batch_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n" + "\n".join(L))
