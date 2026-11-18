"""Calibrate DYN["yaw"]: the residual yaw moment (kgf·cm) the transition test must tolerate so that the REAL hand moves pass the
3-point (hand in the air) statics at the real pelvis before the move. Reports the minimum slack per move (bisection) and the value
that lets all / 90% of them pass. usage: calib_yaw.py <analysis_dir> [--verified]
"""
import sys, os, csv, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from eval_success import at


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--verified", action="store_true"); a = ap.parse_args(); A = a.analysis_dir
    moves = [m for m in csv.DictReader(open(os.path.join(A, "stance", "corpus_moves.csv"), encoding="utf-8-sig")) if m["full"] == "1" and m["limb"][1] == "H" and (not a.verified or m["verified"] == "1")]
    climbers = {list(r.values())[0]: r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig"))}
    holds, coeffs, rows = {}, {}, []
    for m in moves:
        g, p = m["problem"], m["person"]
        if g not in holds: holds[g] = S.load_holds(json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8"))); coeffs[g] = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), holds[g])
        H, co = holds[g], coeffs[g]; c = climbers[p]; body = S.body_row(c); W = body["weight"]
        frm = {l: m[l + "_from"] for l in S.LIMBS}; during = {**frm, m["limb"]: None}
        if any(h not in H for h in frm.values()): continue
        Jf = at(body, float(m["pelvis_x_from"]), float(m["pelvis_y_from"]), float(m["lean_from"])); Jfi = {k: v[0] for k, v in Jf.items() if k != "lean"}
        cs = S.contacts_of(during, H, co, Jfi, S.geom_of(body, Jf, 0, during, H), body); com = S.com(body, Jfi, during, H)
        f = lambda slack: S.static_margin(cs, com, W, slack)
        lo, hi = 0.0, 5000.0
        if f(hi) < 1.0: need = None
        elif f(0.0) >= 1.0: need = 0.0
        else:
            for _ in range(20):
                mid = (lo + hi) / 2
                if f(mid) >= 1.0: hi = mid
                else: lo = mid
            need = hi
        rows.append(dict(video=m["video"], problem=g, limb=m["limb"], to=m["hold_to"], need_kgf_cm=None if need is None else round(need), need_Nm=None if need is None else round(need * 9.81 / 100, 1), strict_margin=round(f(0.0), 2)))
        print(rows[-1])
    ok = [r["need_kgf_cm"] for r in rows if r["need_kgf_cm"] is not None]
    L = [f"hand moves {len(rows)} | pass with strict statics {sum(r['strict_margin'] >= 1 for r in rows)} | never pass (even with 5000 kgf·cm slack) {sum(r['need_kgf_cm'] is None for r in rows)}",
         f"slack needed (kgf·cm): {sorted(ok)}" if ok else "no move needs slack",
         f"DYN['yaw'] to pass all solvable: {max(ok) if ok else 0} kgf·cm = {max(ok) * 9.81 / 100 if ok else 0:.0f} N·m | 90%: {np.percentile(ok, 90):.0f} kgf·cm" if ok else ""]
    with open(os.path.join(A, "stance", "calib_yaw.csv"), "w", newline="", encoding="utf-8-sig") as fo: w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    open(os.path.join(A, "stance", "calib_yaw.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": main()
