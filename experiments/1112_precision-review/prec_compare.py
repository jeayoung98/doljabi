"""The two precision reviews side by side (11/12): same 25 stances, same model and rules, only the holds shown differ.
  easy      = candidates know only the holds this climber touched (run/tf_misses/prec_review, labels_1111_jjy.json)
  realistic = candidates know every clicked hold of the problem (run/tf_misses/prec_review_allholds, labels_1112_jjy.json)
Also: near-duplicate cards (same limbs, every target within DUP arm: two click points on one hold pass the 0.15 arm
dedupe of knn.dedupe) merged into one move, and whether the judge gave the two cards of such a pair the same label.
Input (in run/): the cards.json and label files of the two reviews, tf_misses/cands_point_1111.pkl and before_dedupe_1112/
  (the candidate lists the cards were made from, before "one candidate a hold"), route/recall.json.
Usage (from run/, R = <repo>; numpy only): PYTHONPATH=$R/src python $R/experiments/1112_precision-review/prec_compare.py  -> run/prec_compare.txt
"""
import json, pickle, itertools, collections, numpy as np, knn

DUP = 0.3
D = knn.load(); out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def load(tag, ca, cw, lab):
    """The cards point into the candidate lists they were drawn from: the lists of 11/11, before 'one candidate a hold'."""
    C = json.load(open(f"tf_misses/prec_review{tag}/cards.json", encoding="utf-8")); L = json.load(open(f"tf_misses/prec_review{tag}/{lab}"))
    CA = pickle.load(open(ca, "rb")); CW = pickle.load(open(cw, "rb"))
    for c in C:
        i = c["row"]; c["v"] = L.get(str(c["n"]))
        if c["kind"] == "real": c["mv"], c["eb"] = D["mv"][i], D["eb"][i]
        elif c["kind"] == "wall": c["mv"], c["eb"], _ = CW[i][c["k"]]
        else: m, t, _ = CA[i][c["k"]]; c["mv"], c["eb"] = m, np.where(m[:, None], t, D["ea"][i])
    G = collections.defaultdict(list)
    for c in C: G[c["row"]].append(c)
    return G


def same(a, b):
    return (a["mv"] == b["mv"]).all() and np.linalg.norm(a["eb"][a["mv"]] - b["eb"][a["mv"]], axis=1).max() < DUP


def stats(G, lenient):
    use = lambda c: c["v"] == "ok" or (lenient and c["v"] == "meh"); r = {}; J = [c for cs in G.values() for c in cs if c["v"]]
    for k, sel in (("control: the real move", lambda c: c["real"]), ("first pick", lambda c: c["kind"] == "top1"), ("first 3 picks", lambda c: c["kind"].startswith("top")),
                   ("other candidates", lambda c: c["kind"] == "other"), ("foot wall options", lambda c: c["kind"] == "wall")):
        v = [use(c) for c in J if sel(c)]; r[k] = (np.mean(v), len(v))
    top = {i: [c for c in cs if c["kind"].startswith("top") and c["v"]] for i, cs in G.items()}
    r["a usable move in the first 3"] = (np.mean([any(use(c) for c in t) for t in top.values()]), len(top))
    uniq = {}                                            # distinct moves among the first 3 (near-duplicates merged, the better label kept)
    for i, t in top.items():
        u = []
        for c in sorted(t, key=lambda c: c["kind"]):
            j = next((x for x in u if same(x[0], c)), None)
            if j: j.append(c)
            else: u.append([c])
        uniq[i] = [any(use(c) for c in grp) for grp in u]
    r["distinct moves in the first 3"] = (np.mean([len(u) for u in uniq.values()]), len(uniq))
    r["usable distinct moves in the first 3"] = (np.mean([sum(u) for u in uniq.values()]), len(uniq))
    num = den = 0.0
    for cs in G.values():
        t = [use(c) for c in cs if c["kind"].startswith("top") and c["v"]]; o = [use(c) for c in cs if c["kind"] == "other" and c["v"]]; n = cs[0]["n_list"]
        num += sum(t) + (np.mean(o) * (n - len(t)) if o else 0); den += len(t) + (n - len(t) if o else 0)
    pl = num / den; pw = r["foot wall options"][0]; nl = np.mean([cs[0]["n_list"] for cs in G.values()]); nw = np.mean([cs[0]["n_wall"] for cs in G.values()])
    r["precision of the list"] = (pl, round(nl, 1)); r["precision with the wall options"] = ((pl * nl + pw * nw) / (nl + nw), round(nl + nw, 1))
    return r


OLD = "before_dedupe_1112"                              # copies made by hand before adopt_dedupe.py rewrote the lists (11/12)
E = load("", "tf_misses/cands_point_1111.pkl", f"{OLD}/cands_wall.pkl", "labels_1111_jjy.json")
R = load("_allholds", f"{OLD}/route/tf_misses/cands.pkl", f"{OLD}/route/tf_misses/cands_wall.pkl", "labels_1112_jjy.json"); assert set(E) == set(R)
REC = {"easy": (0.762, 0.793), "realistic": tuple(json.load(open(f"{OLD}/route/recall.json")).values())[:2]}   # point rule, the lists that were judged
f1 = lambda p, r: 2 * p * r / (p + r)
P(f"{len(E)} stances, one judge; cards judged: easy {sum(bool(c['v']) for cs in E.values() for c in cs)}, realistic {sum(bool(c['v']) for cs in R.values() for c in cs)}")
for lab, G in (("easy", E), ("realistic", R)):
    P(f"  {lab}: labels " + str(dict(collections.Counter(c["v"] for cs in G.values() for c in cs if c["v"]))) + "; by card type " +
      "; ".join(f"{k} {dict(collections.Counter(c['v'] for cs in G.values() for c in cs if c['v'] and c['kind'][:3] == k[:3]))}" for k in ("top", "other", "wall", "real")))
for name, len_ in (("strict (usable only)", False), ("lenient (usable + unsure)", True)):
    a, b = stats(E, len_), stats(R, len_); P(f"\n{name:44s}  easy            realistic")
    for k in a: P(f"  {k:42s}  {a[k][0]:.2f} ({a[k][1]})    {b[k][0]:.2f} ({b[k][1]})")
    for j, k in enumerate(("precision of the list", "precision with the wall options")):
        P(f"  {'F1, ' + ('list' if j == 0 else 'list + wall') + ' (recall of the real move)':42s}  {f1(a[k][0], REC['easy'][j]):.2f} (recall {REC['easy'][j]:.3f})    {f1(b[k][0], REC['realistic'][j]):.2f} (recall {REC['realistic'][j]:.3f})")
P(f"\nnear-duplicate cards (same limbs, targets within {DUP} arm) in one stance")
for lab, G in (("easy", E), ("realistic", R)):
    pr = [(a, b) for cs in G.values() for a, b in itertools.combinations([c for c in cs if c["v"]], 2) if same(a, b)]
    P(f"  {lab}: {len(pr)} pairs in {len({a['row'] for a, _ in pr})} stances; the judge gave both cards the same label in {np.mean([a['v'] == b['v'] for a, b in pr]):.2f}; "
      f"pairs inside the first 3: {sum(a['kind'].startswith('top') and b['kind'].startswith('top') for a, b in pr)}")
P("\nper stance, strict: usable among the first 3 (easy -> realistic); first pick label")
for i in E:
    e = [c["v"] for c in sorted(E[i], key=lambda c: c["kind"]) if c["kind"].startswith("top")]; r = [c["v"] for c in sorted(R[i], key=lambda c: c["kind"]) if c["kind"].startswith("top")]
    P(f"  {D['vid'][i]} row {i}: {e} -> {r}")
open("prec_compare.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
