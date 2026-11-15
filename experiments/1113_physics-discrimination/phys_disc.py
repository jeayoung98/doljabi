"""Can the coarse physics check tell the moves a person judged "no" from the usable ones? (11/13, S15P31A203-441)

coarse_check passes 99.7% of real moves and drops next to nothing of the transformer's candidates. The precision review
(437: 25 stances, one judge, cards labelled ok / meh / no, twice: candidates from the touched holds and from every hold
of the problem) found 33 "no" cards. All judged cards had already passed the veto (the lists they were drawn from only
hold veto-passed candidates), so pass / fail cannot separate them. Asked here instead:
  1. the veto on the cards again, by label and kind of card (a check that the above is true);
  2. do the physics numbers rank "no" above "ok"? AUC of
       effort    coarse_check.effort: hand load under the realistic limits (inf = no static balance)
       tightness the smallest reach scale REACH_X of GRID at which the move still passes (1.0 = only just reachable)
       length    the longest displacement of a moving limb (arm) - not physics, the plain baseline to beat
     with a 95% interval from a bootstrap over the stances;
  3. tightening the veto: reject rate by label as REACH_X goes down (1.0 to 0.5), beside the reject rate of real moves (test v2,
     the people's own moves). A useful threshold drops "no" cards well before it drops real moves.
Nothing is adopted: coarse_check's limits stay as they are. The judge's "no" also covers things physics cannot see
(a hold of another problem under the limb); the labels do not record the reason.
Input (in run/): what knn.load reads; tf_misses/prec_review{,_allholds}/cards.json and the label files of 437;
  tf_misses/cands_point_1111.pkl and before_dedupe_1112/ (the lists the cards were drawn from, see prec_compare.py).
Usage (from run/, R = <repo>; numpy + scipy, no torch; about 1 min on 6 cores): PYTHONPATH=$R/src [NPROC=6] python $R/experiments/1113_physics-discrimination/phys_disc.py
  -> run/phys_disc.txt
CPU: the pool is pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, json, pickle, time, multiprocessing, numpy as np

GRID = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)   # 0.75 was the floor at first: most cards still passed there
OLD = "before_dedupe_1112"
SETS = (("touched", "", "tf_misses/cands_point_1111.pkl", f"{OLD}/cands_wall.pkl", "labels_1111_jjy.json"),
        ("all holds", "_allholds", f"{OLD}/route/tf_misses/cands.pkl", f"{OLD}/route/tf_misses/cands_wall.pkl", "labels_1112_jjy.json"))
# the second judge (a teammate, 11/13): the first 5 entries of either order on the same 25 stances, all-holds condition, drawn by
# topk_order.py rater2 (run folder) from the list after "one candidate a hold". No wall options in this set.
SETS2 = (("all holds, second judge", "_rater2", "route/tf_misses/cands.pkl", None, "labels_1113_teammate.json"),)


def work(a):
    """(ea, ca, eb, cb, mv, with_effort) -> (pass at each REACH_X of GRID, reason at 1.0, effort or nan)."""
    import coarse_check as C
    ea, ca, eb, cb, mv, eff = a; ps = []; why = ""
    try:
        for x in GRID:
            C.REACH_X = x; ok, w, _ = C.check(ea, ca, eb, cb, mv); ps.append(ok)
            if x == 1.0: why = w
    finally: C.REACH_X = 1.0
    return ps, why, (C.effort(ea, ca, eb, cb, mv) if eff else np.nan)


def auc(score, pos):
    """Chance that a positive card scores above a negative one (ties count half); nan when a side is empty."""
    s, p = np.asarray(score, float), np.asarray(pos, bool)
    if p.all() or not p.any(): return np.nan
    return float(np.mean((s[p][:, None] > s[~p][None]) + 0.5 * (s[p][:, None] == s[~p][None])))


def load_cards(D, sets=SETS):
    """The judged cards of 437 (as prec_compare.load, plus the arrival contacts): dicts with row, label v, kind, mv, eb, cb."""
    cards = []
    for name, tag, ca_f, cw_f, lab in sets:
        C_ = json.load(open(f"tf_misses/prec_review{tag}/cards.json", encoding="utf-8")); L = json.load(open(f"tf_misses/prec_review{tag}/{lab}"))
        CA = pickle.load(open(ca_f, "rb")); CW = pickle.load(open(cw_f, "rb")) if cw_f else None
        for c in C_:
            v = L.get(str(c["n"])); i = c["row"]
            if not v: continue
            if c["kind"] == "real": mv, eb, cb = D["mv"][i], D["eb"][i], np.where(D["mv"][i], D["cb"][i], D["ca"][i])
            elif c["kind"] == "wall": mv, eb, cb = CW[i][c["k"]]
            else: m, t, ct = CA[i][c["k"]]; mv, eb, cb = m, np.where(m[:, None], t, D["ea"][i]), np.where(m, ct, D["ca"][i])
            cards.append(dict(set=name, row=i, v=v, key=f"{dict(_allholds='r', _rater2='t').get(tag, 'e')}:{c['n']}", kind="wall" if c["kind"] == "wall" else "real" if c["kind"] == "real" else "list", real=c["real"],
                              mv=np.asarray(mv, bool), eb=np.asarray(eb), cb=np.asarray(cb)))
    return cards


if __name__ == "__main__":
    assert auc([np.inf, 2, 1, 0], [1, 1, 0, 0]) == 1.0 and auc([np.inf, np.inf], [1, 0]) == 0.5
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # children inherit the mask (as eff_rank.py)
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import knn
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    D = knn.load(); t0 = time.time(); cards = load_cards(D)
    cards2 = load_cards(D, SETS2) if os.path.exists("tf_misses/prec_review_rater2/labels_1113_teammate.json") else []; both = cards + cards2
    te =np.where(D["test"])[0][:int(os.environ.get("ROWS", 10 ** 6))]
    jobs = [(D["ea"][c["row"]], D["ca"][c["row"]], c["eb"], c["cb"], c["mv"], True) for c in both]
    jobs += [(D["ea"][i], D["ca"][i], D["eb"][i], np.where(D["mv"][i], D["cb"][i], D["ca"][i]), D["mv"][i], False) for i in te]
    with multiprocessing.Pool(int(os.environ.get("NPROC", 6))) as pool: res = pool.map(work, jobs, chunksize=4)
    for c, (ps, why, eff) in zip(both, res[:len(both)]):
        c["ps"], c["why"], c["effort"] = np.array(ps), why, eff
        c["tight"] = min([x for x, p in zip(GRID, ps) if p], default=1.05)   # 1.05 = fails even at 1.0
        c["length"] = float(np.linalg.norm(c["eb"][c["mv"]] - D["ea"][c["row"]][c["mv"]], axis=1).max())
    real = np.array([r[0] for r in res[len(both):]])
    P(f"{len(cards)} judged cards on {len({c['row'] for c in cards})} stances (the first judge, two hold conditions), {len(te)} real moves of test v2; "
      f"labels {dict(zip(*np.unique([c['v'] for c in cards], return_counts=True)))}   [{time.time() - t0:.0f}s]")

    P("\n1. the veto as it is (REACH_X 1.0): pass rate by label (cards)")
    for kind in ("list", "wall", "real", "any"):
        cs = [c for c in cards if kind == "any" or c["kind"] == kind]
        P(f"  {kind:5s} " + "   ".join(f"{v} {np.mean([c['ps'][0] for c in cs if c['v'] == v]):.3f} ({sum(c['v'] == v for c in cs)})" for v in ("ok", "meh", "no") if any(c["v"] == v for c in cs)))
    P("  reasons of the failures: " + str(dict(zip(*np.unique([c["why"] for c in cards if not c["ps"][0]], return_counts=True)))))

    P("\n2. do the physics numbers rank the judged cards? AUC (0.5 = says nothing; above 0.5 = higher for the worse label), 95% interval by bootstrap over stances")
    rows = sorted({c["row"] for c in cards}); rng = np.random.default_rng(0); draws = [rng.choice(rows, len(rows)) for _ in range(1000)]
    def line(cs, feat, pos, neg):
        cs = [c for c in cs if c["v"] in pos + neg]; by = {r: [c for c in cs if c["row"] == r] for r in rows}
        f = lambda L: auc([c[feat] for c in L], [c["v"] in pos for c in L])
        b = [f([c for r in dr for c in by[r]]) for dr in draws]; b = [x for x in b if not np.isnan(x)]
        return f"{f(cs):.2f} ({np.percentile(b, 2.5):.2f} to {np.percentile(b, 97.5):.2f})" if b else "  -"
    for lab, sel in (("list cards (hold candidates)", lambda c: c["kind"] != "wall"), ("foot wall options", lambda c: c["kind"] == "wall"), ("all cards", lambda c: True)):
        cs = [c for c in cards if sel(c)]; n = {v: sum(c["v"] == v for c in cs) for v in ("ok", "meh", "no")}
        P(f"  {lab}: ok {n['ok']}, meh {n['meh']}, no {n['no']}")
        for feat in ("effort", "tight", "length"):
            P(f"    {feat:10s} no vs ok {line(cs, feat, ('no',), ('ok',)):>22s}   no + meh vs ok {line(cs, feat, ('no', 'meh'), ('ok',)):>22s}   "
              f"median ok / meh / no: " + " / ".join(f"{np.median([c[feat] for c in cs if c['v'] == v]):.2f}" if n[v] else "-" for v in ("ok", "meh", "no")))
        P(f"    effort is inf (no static balance): " + " / ".join(f"{v} {np.mean([np.isinf(c['effort']) for c in cs if c['v'] == v]):.2f}" for v in ("ok", "meh", "no") if n[v]))

    P("\n3. tightening the reach limit: reject rate (the veto in use is REACH_X 1.0)")
    P(f"  {'REACH_X':>8s}{'real moves':>12s}{'ok':>8s}{'meh':>8s}{'no':>8s}{'no, list':>10s}{'no, wall':>10s}   control cards (the real move, judged ok or meh)")
    for j, x in enumerate(GRID):
        rj = lambda cs: f"{1 - np.mean([c['ps'][j] for c in cs]):.3f}" if cs else "-"
        P(f"  {x:8.2f}{1 - real[:, j].mean():12.3f}" + "".join(f"{rj([c for c in cards if c['v'] == v]):>8s}" for v in ("ok", "meh", "no"))
          + f"{rj([c for c in cards if c['v'] == 'no' and c['kind'] != 'wall']):>10s}{rj([c for c in cards if c['v'] == 'no' and c['kind'] == 'wall']):>10s}   {rj([c for c in cards if c['real']])}")
    RF = "tf_misses/no_reasons_jjy.json"                                  # from no_reason.py's page: {"<set>:<n>": [reach / stay / dab / other]}
    if os.path.exists(RF):
        W = json.load(open(RF)); no = [c for c in cards if c["v"] == "no"]
        for c in no: c["r"] = set(W.get(c["key"], []))
        phys = [c for c in no if c["r"] & {"reach", "stay"}]; dab = [c for c in no if "dab" in c["r"] and not c["r"] & {"reach", "stay"}]
        P(f"\n4. \"no\" by the judge's reason ({RF}): tagged {sum(bool(c['r']) for c in no)} of {len(no)}; "
          + ", ".join(f"{k} {sum(k in c['r'] for c in no)}" for k in ("reach", "stay", "dab", "other"))
          + f"; physical (reach or stay) {len(phys)} (list {sum(c['kind'] != 'wall' for c in phys)}, wall {sum(c['kind'] == 'wall' for c in phys)}), "
          f"dab only {len(dab)} (list {sum(c['kind'] != 'wall' for c in dab)}, wall {sum(c['kind'] == 'wall' for c in dab)})")
        okc = [c for c in cards if c["v"] == "ok"]
        for lab, grp in (("physical no vs ok", phys), ("dab-only no vs ok", dab)):
            if grp: P(f"  AUC, {lab:18s} " + "   ".join(f"{feat} {line(okc + grp, feat, ('no',), ('ok',))}" for feat in ("effort", "tight", "length")))
        P(f"  reject rate as the reach limit tightens: REACH_X, real moves, ok, physical no, dab-only no")
        for j, x in enumerate(GRID):
            rj = lambda cs: f"{1 - np.mean([c['ps'][j] for c in cs]):.3f}" if cs else "-"
            P(f"  {x:8.2f}{1 - real[:, j].mean():12.3f}{rj(okc):>8s}{rj(phys):>8s}{rj(dab):>8s}")
    if cards2:                                                            # the same questions against the second judge's labels
        n2 = {v: sum(c["v"] == v for c in cards2) for v in ("ok", "meh", "no")}
        P(f"\n5. the second judge (a teammate): {len(cards2)} cards on {len({c['row'] for c in cards2})} of the same stances, all-holds condition, hold candidates only; "
          f"ok {n2['ok']}, meh {n2['meh']}, no {n2['no']}; pass rate at REACH_X 1.0: " + " ".join(f"{v} {np.mean([c['ps'][0] for c in cards2 if c['v'] == v]):.3f}" for v in ("ok", "meh", "no")))
        for feat in ("effort", "tight", "length"):
            P(f"    {feat:10s} no vs ok {line(cards2, feat, ('no',), ('ok',)):>22s}   no + meh vs ok {line(cards2, feat, ('no', 'meh'), ('ok',)):>22s}   "
              f"median ok / meh / no: " + " / ".join(f"{np.median([c[feat] for c in cards2 if c['v'] == v]):.2f}" for v in ("ok", "meh", "no")))
        P(f"  reject rate as the reach limit tightens: REACH_X, real moves, ok, meh, no")
        for j, x in enumerate(GRID):
            P(f"  {x:8.2f}{1 - real[:, j].mean():12.3f}" + "".join(f"{1 - np.mean([c['ps'][j] for c in cards2 if c['v'] == v]):8.3f}" for v in ("ok", "meh", "no")))
    P(f"\n{time.time() - t0:.0f}s total")
    open("phys_disc.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
