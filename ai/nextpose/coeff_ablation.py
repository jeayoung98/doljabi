"""Does the hold model's directional capacity (pull8/push8) change the candidate set and the real move's rank?
For every full move of one problem, run the move search from the stance before the move under several coefficient tables:
  model F=k   pull8/push8 from holds/<G>_coeffs.json, feet press push8 × k (FOOT8 sweep: are small chips underrated for feet?)
  type        the type defaults only (wedge model, pull8/push8 stripped)
  all-jug     every hold judged like a jug (what the engine did before any hold model)
Reports per move: candidates, graded ok, the real move's grade / margin during the move / rank among all candidates (by min(end, during)).
usage: coeff_ablation.py <analysis_dir> <problem> [--foot 1.5,3,5]
"""
import sys, os, csv, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("problem"); ap.add_argument("--foot", default="1.5,3,5"); a = ap.parse_args(); A, g = a.analysis_dir, a.problem
    S.GRID["static_samples"] = 10
    moves = [m for m in csv.DictReader(open(os.path.join(A, "stance", "corpus_moves.csv"), encoding="utf-8-sig")) if m["full"] == "1" and m["problem"] == g]
    climbers = {list(r.values())[0]: r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig"))}
    H = S.load_holds(json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8"))); model = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), H)
    typeonly = {h: {k: v for k, v in c.items() if k not in ("pull8", "push8")} for h, c in model.items()}
    alljug = {h: {**S.DEFAULT_BY_TYPE["jug"], "type": "unknown"} for h in H}
    configs = [(f"model F={f}", model, float(f)) for f in a.foot.split(",")] + [("type", typeonly, S.FOOT8), ("all-jug", alljug, S.FOOT8)]
    out, foot0 = [], S.FOOT8
    for m in moves:
        body = S.body_from(*(climbers[m["person"]][k] for k in ("키(cm)", "윙스팬(cm)", "몸무게(kg)")))
        frm = {l: m[l + "_from"] for l in S.LIMBS}; limb, to = m["limb"], m["hold_to"]; nxt = {**frm, limb: to}
        J = S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in nxt.values()], body)); reach = S.reach_sets(frm, H, body, J, False)
        for name, co, f in configs:
            S.FOOT8 = f; mv = S.search_moves(frm, H, body, co, J, reach)
            score = lambda r: min(r["margin_end"] or 0, r["margin_during"] or 0)
            ranked = sorted(mv, key=lambda r: -score(r)); tr = next((r for r in mv if r["limb"] == limb and r["hold"] == to), None)
            out.append(dict(video=m["video"][-6:], t=m["t_to"], move=f"{limb}→{to.split('-')[-1]}", config=name, cands=len(mv), ok=sum(r["grade"] in ("safe", "marginal") for r in mv),
                            real_grade=tr["grade"] if tr else "unreachable", real_during=round(tr["margin_during"], 2) if tr else None, real_end=round(tr["margin_end"], 2) if tr else None,
                            real_rank=(ranked.index(tr) + 1) if tr else None, ties_top=sum(1 for r in mv if score(r) >= S.S_MAX - 1e-6)))
    S.FOOT8 = foot0
    os.makedirs(os.path.join(A, "stance", g), exist_ok=True)
    with open(os.path.join(A, "stance", g, "coeff_ablation.csv"), "w", newline="", encoding="utf-8-sig") as fo:
        w = csv.DictWriter(fo, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"{'move':10s} {'config':12s} {'cands':>5s} {'ok':>3s} {'real':12s} {'during':>6s} {'end':>5s} {'rank':>4s} {'top-ties':>8s}")
    for r in out: print(f"{r['move']:10s} {r['config']:12s} {r['cands']:5d} {r['ok']:3d} {r['real_grade']:12s} {str(r['real_during']):>6s} {str(r['real_end']):>5s} {str(r['real_rank']):>4s} {r['ties_top']:8d}")
    print("\nper config: mean ok / cands | real move during>=1 | real grade ok | median rank")
    for name, *_ in configs:
        sub = [r for r in out if r["config"] == name]
        print(f"  {name:12s} ok {np.mean([r['ok'] for r in sub]):5.1f} / {np.mean([r['cands'] for r in sub]):5.1f} | during>=1 {sum((r['real_during'] or 0) >= 1 for r in sub)}/{len(sub)} | "
              f"grade ok {sum(r['real_grade'] in ('safe', 'marginal') for r in sub)}/{len(sub)} | rank median {np.median([r['real_rank'] for r in sub if r['real_rank']]):.0f}")


if __name__ == "__main__": main()
