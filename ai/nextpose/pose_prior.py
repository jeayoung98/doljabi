"""Pose prior from the REAL stances in the corpus (4 limbs known, real pelvis + lean from MediaPipe).
Measures, per limb, how far the climber actually extends it (d/L), how far the hand/foot sits above its shoulder/hip (dy/L) and
outward (dx/L), plus the trunk lean → mean / std per hand & foot → tools/eval/pose_prior.json. stance_search.comfort() then ranks
pelvis samples by closeness to this distribution instead of "least stretched", and judge() drops samples beyond PRIOR['zmax'].
--compare: for every real 4-known stance, judge with the old comfort and with the prior and report how far the chosen pelvis is
from the real one (the number that said the engine draws squashed poses: 16–52 cm on G16).
usage: pose_prior.py <analysis_dir> [--verified] [--compare] [--problem G16]
"""
import sys, os, csv, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_prior.json")


def load_all(A):
    hm = {}; H = {}; body = {}
    for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig")):
        body[r["사람"]] = S.body_row(r)
    def holds(g):
        if g not in H: hm[g] = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); H[g] = S.load_holds(hm[g])
        return H[g]
    return body, holds


def robust(v):
    """[median, 1.4826·MAD]: the corpus has MediaPipe glitches (a lean of 138°), so mean/std would be inflated"""
    med = float(np.median(v)); return [round(med, 4), round(float(1.4826 * np.median(np.abs(v - med))) + 1e-6, 4)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--verified", action="store_true"); ap.add_argument("--compare", action="store_true"); ap.add_argument("--problem", default="")
    a = ap.parse_args(); A = a.analysis_dir; body, holds = load_all(A)
    rows = [r for r in csv.DictReader(open(os.path.join(A, "stance", "corpus_stances.csv"), encoding="utf-8-sig")) if r["known"] == "4" and (not a.verified or r["verified"] == "1") and (not a.problem or r["problem"] == a.problem)]
    prior, per, z = fit_prior(rows, body, holds, "stance/corpus_stances.csv known=4" + (" verified" if a.verified else ""))
    lines = [f"pose prior from {len(rows)} real stances ({prior['source']}): median ± 1.4826·MAD", f"  hand  ext d/L {prior['H']['ext']}  dy/L {prior['H']['dy']}  dx/L {prior['H']['dx']}",
             f"  foot  ext d/L {prior['F']['ext']}  dy/L {prior['F']['dy']}  dx/L {prior['F']['dx']}", f"  lean  {prior['lean']} deg", f"  worst limb |z| over real stances: median {np.median(z):.2f}  75% {np.percentile(z, 75):.2f}  90% {np.percentile(z, 90):.2f}  97.5% {np.percentile(z, 97.5):.2f}  max {z.max():.2f}  → zmax {prior['zmax']}  (real stances kept: {(z <= prior['zmax']).mean():.0%})"]
    main_rest(a, A, body, holds, prior, per, lines)


def fit_prior(rows, body, holds, source):
    """prior dict from real 4-known stance rows; also returns per-row (row, stance, J) and each row's worst limb |z|.
    Split out (11/03) so lopo_eval.py can refit it without the held-out problem"""
    samples = {"H": [], "F": []}; leans = []; per = []
    for r in rows:
        st = {l: r[l] for l in S.LIMBS}; Hg = holds(r["problem"]); b = body[r["person"]]
        J = S.joints(b, dict(x=np.array([float(r["pelvis_x"])]), y=np.array([float(r["pelvis_y"])]), lean=np.array([float(r["lean"])])))
        f = S.pose_features(st, Hg, b, J)
        for k in ("H", "F"): samples[k] += [tuple(v[0] for v in lf) for lf in f[k]]
        leans.append(float(r["lean"])); per.append((r, st, J))
    prior = {"n_stances": len(rows), "source": source}
    for k in ("H", "F"):
        X = np.array(samples[k]); prior[k] = {n: robust(X[:, i]) for i, n in enumerate(S.POSE_FEATS)}
    prior["lean"] = robust(np.array(leans))
    S.PRIOR = dict(prior, lean=[prior["lean"][0], 1e9]); z = np.array([S.pose_z(st, holds(r["problem"]), body[r["person"]], J)[1][0] for r, st, J in per])   # limb features only: the grid's lean is ±25° anyway and the corpus has lean glitches (138°)
    prior["zmax"] = round(float(np.percentile(z, 97.5) * 1.15), 2); S.PRIOR = prior   # ponytail: 97.5th percentile of the real stances' worst limb |z| plus slack; the 5-cm grid never lands exactly on the real pelvis
    return prior, per, z


def main_rest(a, A, body, holds, prior, per, lines):
    json.dump(prior, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False); print("\n".join(lines)); print("wrote", OUT)
    if a.compare:
        res = []
        for r, st, J in per:
            Hg = holds(r["problem"]); b = body[r["person"]]; co = S.coeff_table(os.path.join(A, "holds", r["problem"] + "_coeffs.json"), Hg)
            Jg = S.joints(b, S.make_grid([(Hg[h]["x"], Hg[h]["y"]) for h in st.values()], b)); real = (float(r["pelvis_x"]), float(r["pelvis_y"]), float(r["lean"]))
            out = {}
            for name, pr in (("old", None), ("prior", prior)):
                S.PRIOR = pr; j = S.judge(st, Hg, b, co, Jg)
                out[name] = (np.hypot(j["pelvis"][0] - real[0], j["pelvis"][1] - real[1]), abs(j["pelvis"][2] - real[2]), j["margin"]) if j["pelvis"] else (np.nan, np.nan, 0.0)
            res.append((r["problem"], r["person"], r["video"], out)); print(r["problem"], r["person"], " ".join(f"{k}: pelvis {v[0]:5.1f} cm lean {v[1]:4.1f} deg margin {v[2]:.2f}" for k, v in out.items()))
        S.PRIOR = prior
        for k in ("old", "prior"):
            d = np.array([o[k][0] for *_, o in res]); le = np.array([o[k][1] for *_, o in res]); m = np.array([o[k][2] for *_, o in res])
            lines.append(f"compare {k:5s}: pelvis error median {np.nanmedian(d):.1f} cm  mean {np.nanmean(d):.1f}  >20cm {np.mean(d > 20):.0%}  | lean error median {np.nanmedian(le):.1f} deg | real stance margin ≥1: {np.mean(m >= 1):.0%}  unreachable {np.isnan(d).mean():.0%}")
        print("\n".join(lines[-2:]))
    open(os.path.join(A, "stance", "pose_prior.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__": main()
