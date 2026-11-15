"""Hold candidates and foot wall candidates inside one budget of 10 (11/13, S15P31A203-438).

Why: the foot wall list beside the transformer's top 10 lifts wall arrivals (cands_wall.py), but the row then shows
17.9 candidates instead of 7.9. Any longer list has a higher recall, so the lists are compared here at the same size.
  1. Fixed split of 10 slots: the first nt of the transformer list + the first nw of the foot wall list
     (10+0, 9+1, 8+2, 7+3, 5+5). The transformer list is shorter than 10 on most rows (7.9 on average), so
     "fill" = the whole transformer list + wall candidates only in the slots it leaves empty (no hold candidate is lost).
  2. Conditional: wall candidates only on rows where the net itself wants a foot where no hold is. Gate score = the
     score of the row's best foot wall spot (wall_recall.lists, "wall only, any-contact, feet": the probability mass of
     the hypotheses that send a foot near that spot). Rows above the threshold get the split, the others stay 10+0.
     The thresholds are shares of test v2 rows, so this part reads the test set: a curve to look at, not a tuned number.
Scoring as cands_wall.py: a row counts when the real move is in the transformer part (tf_curve.rank_split; point rule
= within knn.HIT of the click, hold rule = on the same hold region) or a real wall arrival has a wall candidate of the
same limb within the radius (0.3 = knn.WALL_TOL, 0.5). Rows: all / with a wall arrival / the rest.
Nothing is retrained for part 1: the lists are run/tf_misses/cands.pkl and cands_wall.pkl. Part 2 needs the wall scores,
which are not saved, so the seed 0 net is trained again and checked against cands.pkl.
Input (in run/): what knn.load reads, tf_misses/cands.pkl (adopt_dedupe.py), tf_misses/cands_wall.pkl (cands_wall.py).
Usage (from run/, R = <repo>, needs torch; a few minutes): PYTHONPATH=$R/src python $R/experiments/1113_wall-budget/wall_budget.py
  -> run/wall_budget.txt
CPU: pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, sys, pathlib, pickle, numpy as np
for _d in ("1111_efficiency-from-data", "1111_wall-candidates"):       # wall_recall.py and wall_score.py live in those experiment folders
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / _d))

BUDGET = 10
SPLITS = [(10, 0), (9, 1), (8, 2), (7, 3), (5, 5)]


def pick(c, w, nt, nw):
    """c transformer list, w wall list (both best first) -> (transformer part, wall part). nw None = fill the empty slots."""
    c = c[:nt]
    return c, w[:BUDGET - len(c) if nw is None else nw]


def auc(score, pos):
    """Chance that a positive row scores above a negative one (ties count half)."""
    s, p = np.asarray(score, float), np.asarray(pos, bool)
    return float(np.mean((s[p][:, None] > s[~p][None]) + 0.5 * (s[p][:, None] == s[~p][None])))


if __name__ == "__main__":
    assert [len(x) for x in pick(list(range(8)), list(range(10)), 10, None)] == [8, 2] and [len(x) for x in pick(list(range(8)), list(range(10)), 7, 3)] == [7, 3]
    assert auc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0 and auc([1, 1], [1, 0]) == 0.5
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # as eff_rank.py: keep the laptop under 80%
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import knn, tf_curve as T, wall_recall as W, wall_score as WS
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    D = W.D; te = np.where(D["test"])[0]
    CA = pickle.load(open("tf_misses/cands.pkl", "rb")); CW = pickle.load(open("tf_misses/cands_wall.pkl", "rb"))
    tf = [CA[i] for i in te]; wall = [CW[int(i)] for i in te]
    wm = np.array([bool(WS.real_walls(i)) for i in te]); sets = [("all", np.ones(len(te), bool)), ("wall rows", wm), ("the rest", ~wm)]
    P(f"test v2 {len(te)} rows: {wm.sum()} with a real wall arrival, {(~wm).sum()} without; transformer list {np.mean([len(c) for c in tf]):.1f} a row "
      f"(rows with 10: {np.mean([len(c) == 10 for c in tf]):.3f}), foot wall list {np.mean([len(w) for w in wall]):.1f} a row")

    def hits(parts, hold, r):
        """parts [(transformer part, wall part)] per test row -> bool per row."""
        h = np.zeros(len(te), bool)
        for k, (i, (c, w)) in enumerate(zip(te, parts)):
            h[k] = T.rank_split(D, i, c, hold=hold) < np.inf
            if not h[k] and wm[k]:
                spots = [(int(l), tgt[l]) for mv, tgt, ct in c for l in np.where(mv & (ct == 1))[0]] + [(int(m.argmax()), e[m.argmax()]) for m, e, _ in w]
                h[k] = WS.near(i, spots) < r
        return h

    RULES = [("point", False, 0.3), ("point", False, 0.5), ("hold", True, 0.3), ("hold", True, 0.5)]
    head = f"  {'':34s}{'candidates':>11s}" + "".join(f"{f'{n} r{r}':>24s}" for n, _, r in RULES)
    sub = f"  {'':34s}{'tf + wall':>11s}" + f"{'all / wall / rest':>24s}" * len(RULES)

    def line(name, parts):
        res = [hits(parts, h, r) for _, h, r in RULES]
        P(f"  {name:34s}{np.mean([len(c) for c, _ in parts]):5.1f} +{np.mean([len(w) for _, w in parts]):4.1f}"
          + "".join(f"{'   ' + ' / '.join(f'{x[s].mean():.3f}' for _, s in sets):>24s}" for x in res))
        return res

    P(f"\n1. fixed split of {BUDGET} slots: real move in the list (rule and wall radius in the header)"); P(head); P(sub)
    base = None; kept = {}
    for nt, nw in SPLITS + [(10, None)]:
        name = f"transformer {nt} + wall {nw}" if nw is not None else "transformer all + wall in empty slots"
        res = line(name, [pick(c, w, nt, nw) for c, w in zip(tf, wall)]); kept[(nt, nw)] = res
        if base is None: base = res
    ref = line("reference: all + wall 10 (no budget)", [pick(c, w, 10, 10) for c, w in zip(tf, wall)])
    assert abs(base[2].mean() - 0.810) < 0.002 and abs(ref[2].mean() - 0.840) < 0.002 and abs(ref[0].mean() - 0.755) < 0.002, "does not reproduce run/cands_wall.txt"
    P("  rows gained / lost against transformer 10 + wall 0 (hold rule, radius 0.3; a wall row is 0.020 of the wall rows)")
    for (nt, nw), res in kept.items():
        if (nt, nw) == SPLITS[0]: continue
        g, l = res[2] & ~base[2], ~res[2] & base[2]
        P(f"    {f'{nt} + {nw}' if nw is not None else 'all + fill':12s} gained {g.sum():3d} (wall rows {(g & wm).sum():2d})   lost {l.sum():3d} (wall rows {(l & wm).sum():2d})")

    # 2. conditional wall candidates: the gate score needs the net
    tr = np.where(np.isin(D["vid"], np.unique(D["vid"][D["train"]])))[0]
    L, tf10 = W.lists(T.train(D, tr, seed=0), te); feet = L["wall only, any-contact, feet"]
    same = np.mean([len(a) == len(b) and all((x[0] == y[0]).all() and np.allclose(x[1][x[0]], y[1][y[0]], atol=1e-3) for x, y in zip(a, b)) for a, b in zip(tf, tf10)])
    gate = np.array([f[0][0] if f else 0.0 for f in feet])
    footwall = np.array([any(l >= 2 for l in WS.real_walls(i)) for i in te])
    P(f"\n2. conditional: wall candidates only on rows whose best foot wall spot scores above a threshold; this net's top 10 equals cands.pkl on {same:.3f} of rows")
    P(f"  gate score: median {np.median(gate):.3f} on rows with a foot wall arrival ({footwall.sum()}), {np.median(gate[~footwall]):.3f} on the others; "
      f"AUC {auc(gate, footwall):.3f} (0.5 = the score says nothing)")
    for nt, nw in ((7, 3), (5, 5), (10, None)):
        P(f"  rows above the threshold get {'transformer ' + str(nt) + ' + wall ' + str(nw) if nw is not None else 'transformer all + wall in empty slots'}, the others transformer 10 + wall 0")
        P(f"  {'rows on (share of foot wall rows on)':34s}{'tf + wall':>11s}" + "".join(f"{f'{n} r{r}':>24s}" for n, _, r in RULES))
        for share in (0.1, 0.2, 0.3, 0.5, 1.0):
            on = gate >= np.quantile(gate, 1 - share) if share < 1 else np.ones(len(te), bool)
            line(f"{on.mean():.2f} ({on[footwall].mean():.2f})", [pick(c, w, nt, nw) if o else pick(c, w, 10, 0) for c, w, o in zip(tf, wall, on)])
    open("wall_budget.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
