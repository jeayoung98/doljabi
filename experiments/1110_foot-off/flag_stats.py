"""Flags in the data and in the recommendations (11/10). Flag = knn.flag_feet (broad, observable definition).
1. Real moves: how many are flagged, how the flagged leg is placed (distance from the hip, side relative to the
   moving hand and to the standing foot), what the foot does in the next move.
2. Test v2: when the person flagged, does a recommendation entry (eff_rank.entries) in the first 1 / 3 carry a flag
   on that foot; when the person did not, how often the first entry carries one.
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1110_foot-off/flag_stats.py  -> run/flag_stats.txt
"""
import sys, csv, pickle, collections, numpy as np, knn
sys.argv = sys.argv[:1]
import eff_rank as E

D = E.D; d = np.load("moves.npz"); ok = np.where(knn.ok_rows(d))[0]; B = d["B"][ok]
m = list(csv.DictReader(open("moves.csv", encoding="utf-8")))
mv, ca, cb, ea, eb = D["mv"], D["ca"], D["cb"], D["ea"], D["eb"]
known = (ca < 3).all(1) & (cb < 3).all(1)
F = {i: knn.flag_feet(mv[i], ca[i], cb[i]) for i in range(len(mv)) if known[i]}
rows = [i for i, f in F.items() if f]
out = [f"real moves {known.sum()}: flagged {len(rows)} ({len(rows) / known.sum():.3f}); "
       f"hand moves that land (one hand) {sum(mv[i][:2].sum() == 1 and (mv[i][:2] & (cb[i][:2] < 2)).any() for i in F)}"]
went = sum(mv[i][f] for i in rows for f in F[i]); out.append(f"  foot taken off in this move {went}, already off before {len(rows) - went}")
# next move of the same attempt
pos = {k: n for n, k in enumerate(ok)}; att = collections.defaultdict(list)
for k, r in enumerate(m): att[r["attempt_id"]].append((int(r["from_frame"]), k))
nxt = {}
for v in att.values():
    v.sort()
    for (_, k), (_, k2) in zip(v, v[1:]): nxt[k] = k2
c = collections.Counter()
for i in rows:
    f = F[i][0]; j = pos.get(nxt.get(ok[i]))
    if j is None: c["no next move"] += 1
    elif not mv[j][f]: c["stays off during the next move"] += 1
    elif cb[j][f] == 2: c["moves, still off"] += 1
    elif np.linalg.norm(eb[j][f] + 0 - ea[i][f]) < knn.HIT * 2 and ca[i][f] < 2: c["goes back to where it was"] += 1
    else: c["lands on another spot"] += 1
out.append("  next move: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
ext, side_hand, cross = [], [], []
for i in rows:
    if not D["body"][i]: continue
    f = F[i][0]; o = 5 - f; hip = B[i][[11, 12], :2].mean(0); foot = eb[i][f] if mv[i][f] else ea[i][f]
    h = int(np.where(mv[i][:2])[0][0]); ext.append(np.linalg.norm(foot - hip))
    side_hand.append(np.sign(foot[0] - hip[0]) != np.sign(eb[i][h][0] - hip[0]))               # leg on the side opposite the reaching hand
    cross.append((foot[0] - ea[i][o][0]) * (1 if f == 3 else -1) < 0)                             # past the standing foot: back / inside flag
ext = np.array(ext)
out.append(f"  flagged leg ({len(ext)} rows with a trusted pose): foot-hip distance median {np.median(ext):.2f} arm, "
           f"p25 {np.percentile(ext, 25):.2f}, p75 {np.percentile(ext, 75):.2f}; over 1.5 arm {np.mean(ext > 1.5):.2f}")
out.append(f"  leg on the side opposite the reaching hand {np.mean(side_hand):.2f}; foot crossed past the standing foot {np.mean(cross):.2f}")
# recommendations
P = pickle.load(open("eff_rank.pkl", "rb")); CA = pickle.load(open("tf_misses/cands.pkl", "rb"))
for att in ("all", "none", "top"):                                    # how air-only candidates are attached (eff_rank.entries)
    for name, by in (("transformer order", False), ("efficiency order", True)):
        hit1 = hit3 = n = fp = nn = 0
        for i, (_, _, cnd) in zip(P["rows"], P["res"]):
            en = E.entries(CA[i], cnd, by, att); fl = [E.entry_flags(i, CA[i], g) for g in en]
            if F.get(i):
                n += 1; hit1 += any(f in fl[0] for f in F[i]) if fl else 0; hit3 += any(f in x for x in fl[:3] for f in F[i])
            elif i in F:
                nn += 1; fp += bool(fl and fl[0])
        out.append(f"attach {att:5s} {name}: person flagged {n} test rows -> flag on that foot in the first entry {hit1 / max(n, 1):.2f}, in the first 3 {hit3 / max(n, 1):.2f}; "
                   f"person did not flag {nn} rows -> first entry carries a flag {fp / max(nn, 1):.2f}")
txt = "\n".join(out); print(txt); open("flag_stats.txt", "w", encoding="utf-8").write(txt + "\n")
