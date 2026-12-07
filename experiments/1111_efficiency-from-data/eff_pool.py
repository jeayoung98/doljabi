"""How many of the enumerated candidates should the efficiency order be allowed to pick from? (11/10)

cands_enum.py gives 27 candidates a row (real move inside 0.91, transformer top 10: 0.76). Ranking all of them by
efficiency (eff_rank.py) breaks the list: the first pick goes 2.2 arm (real moves 0.9) and the real move falls to
@3 0.12, because cost = load per arm gained favours the longest reach and the coarse veto passes it. The short
transformer list was hiding this: its cut was the plausibility filter.
Here: efficiency order only inside the first N hold candidates by the transformer's score (+ wall / air / multi-limb
candidates when OTHERS), the rest appended in the transformer's order. Reuses eff_rank.pkl (no physics rerun).
Input (in run/enum): tf_misses/cands.pkl (cands_enum.py), eff_rank.pkl (src/eff_rank.py run in run/enum), and what knn.load reads.
Usage (from run/enum, R = <repo>, needs torch): PYTHONPATH=$R/src python $R/experiments/1111_efficiency-from-data/eff_pool.py   -> eff_pool.txt
"""
import pickle, numpy as np
import eff_rank as E, tf_curve as T

D = E.D
CA = pickle.load(open("tf_misses/cands.pkl", "rb")); P = pickle.load(open("eff_rank.pkl", "rb"))
is_hold = lambda c: c[0].sum() == 1 and c[2][c[0].argmax()] == 0


def order(i, c, n, others):
    """Entries: efficiency order over the pool (first n hold candidates [+ the non-hold ones]), then the rest as listed."""
    cands = CA[i]; hold = [k for k in range(len(cands)) if is_hold(cands[k])]
    pool = set(hold[:n]) | ({k for k in range(len(cands)) if not is_hold(cands[k])} if others else set())
    sub = lambda keep: ([cands[k] for k in keep], [c[k] for k in keep])
    a, b = sorted(pool), [k for k in range(len(cands)) if k not in pool]
    ea = E.entries(*sub(a)); eb = E.entries(*sub(b), by_cost=False)
    return [(a, g) for g in ea] + [(b, g) for g in eb]            # (index map, entry)


out = [f"{len(P['rows'])} test v2 rows, enumerated candidates ({np.mean([len(CA[i]) for i in P['rows']]):.1f} a row); "
       f"real move: progress median {np.median([r['progress'] for _, r, _ in P['res']]):.2f} arm", "",
       "pool = candidates the efficiency order may pick from; then: first pick vs the real move, and where the real move lands (split)"]
for n, others in ((3, False), (5, False), (5, True), (8, False), (10, False), (10, True), (15, False), (20, True)):
    v, prog, rk = [], [], []
    for i, (_, real, c) in zip(P["rows"], P["res"]):
        O = order(i, c, n, others)
        if O:
            idx, g = O[0]; x = c[idx[g["rep"]]]; v.append(E.versus(x, real)); prog.append(x["progress"])
        rk.append(next((m for m, (idx, g) in enumerate(O) if any(T.rank_split(D, i, [CA[i][idx[k]]]) == 0 for k in g["members"])), np.inf))
    rk = np.array(rk)
    out.append(f"  first {n:2d} holds{' + wall/air/multi' if others else '':17s}: easier {np.mean([a == 'easier' for a, _ in v]):.2f} similar {np.mean([a == 'similar' for a, _ in v]):.2f} "
               f"harder {np.mean([a == 'harder' for a, _ in v]):.2f}, as far {np.mean([b for _, b in v]):.2f}, progress median {np.median(prog):.2f} | "
               + " ".join(f"@{k} {np.mean(rk < k):.3f}" for k in (1, 3, 5, 10, 20)))
txt = "\n".join(out); print(txt); open("eff_pool.txt", "w", encoding="utf-8").write(txt + "\n")
