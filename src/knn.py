"""kNN baseline for the next move, plus the fixed test set and the scoring every model will share.

Data: moves.npz from build_table.py (ok_label rows; D["body"] marks rows whose body pose is trustworthy). Coordinates are arm-length units around the COM of A.
A candidate = (set of limbs that move, target point per moving limb, arrival contact per moving limb).
Hit = same limb set as the truth and every target within HIT (0.15 arm) of the true B limb end.

kNN: key = A limb ends (lh rh lf rf) centred on their own mean + A contacts. Each neighbour lends its
moved-limb set, its per-limb displacement (B end - A end) and its arrival contacts; the displacement is
added to the query's A ends. Neighbours come from train (+ left/right mirror). Near-duplicate candidates
(same limb set, targets within HIT) are merged in rank order.

Also: a prior baseline (limb sets by frequency, median displacement) to show what kNN adds,
a learning curve over 25/50/75/100% of training videos, and bootstrap CIs over test videos.

Usage (server, ~/label_pose): ../pose_cmp/venv/bin/python knn.py  -> knn_result.txt, test_videos.txt
"""
import csv, json, os, pathlib, numpy as np

HIT, KS, LAM, NN, SNAP = 0.15, (1, 3, 5, 10), 0.5, 60, 0.5
WALL_TOL = 0.3          # wall/air arrival: right contact type and within 0.3 arm counts (the whole wall is usable)
SWAP = [1, 0, 3, 2]                                   # lh<->rh, lf<->rf


def ok_rows(d):
    """Rows every script works on: the usable labels (ok_label). Tables from before 11/09 only have 'ok' (= ok_body)."""
    return d["ok_label"] if "ok_label" in d else d["ok"]


def load():
    T = os.environ.get("MOVES", "moves")              # MOVES=moves_241: another table beside the default one
    d = np.load(T + ".npz"); m = list(csv.DictReader(open(T + ".csv", encoding="utf-8")))   # (caches like cands.pkl index rows of the default)
    ok = ok_rows(d)
    vid = np.array([r["video_id"] for r in m])[ok]
    D = dict(ea=d["end_a"][ok], eb=d["end_b"][ok], ca=d["ct_a"][ok].astype(int), cb=d["ct_b"][ok].astype(int),
             mv=d["moved"][ok].astype(bool), vid=vid, split=d["split"][ok],
             body=d["ok_body"][ok] if "ok_body" in d else np.ones(ok.sum(), bool))   # body joints trustworthy
    tv = pathlib.Path("test_videos.txt")              # freeze the test set the first time
    if not tv.exists():
        tv.write_text("\n".join(sorted(set(vid[D["split"] == "test"]))) + "\n")
    test = set(tv.read_text().split())
    D["test"] = np.isin(vid, list(test)); D["train"] = ~D["test"]
    v2 = pathlib.Path("test_v2_videos.txt")           # test v2 (11/09, make_test_v2.py): top attempts, whole problems held out
    if v2.exists() and os.environ.get("TEST") != "v1":
        mt = np.array([r["move_type"] for r in m])[ok]
        D["test"] = np.isin(vid, v2.read_text().split()) & (mt != "prep")          # prep moves are not scored
        D["train"] = ~np.isin(vid, pathlib.Path("test_v2_excluded.txt").read_text().split())
        # 11/13 (469): test v3 (test_v3_videos.txt) and training videos dropped for another reason (train_dropped.txt:
        # no problem-hold clicks, so an overlap with a test problem cannot be ruled out). Both files are optional;
        # without them nothing changes. D["test3"] is not scored by any script yet: once, after everything is frozen.
        v3, dr = pathlib.Path("test_v3_videos.txt"), pathlib.Path("train_dropped.txt")
        D["test3"] = np.isin(vid, v3.read_text().split()) & (mt != "prep") if v3.exists() else np.zeros(len(vid), bool)
        for f in (v3, dr):
            if f.exists(): D["train"] &= ~np.isin(vid, f.read_text().split())
    # hold points of each attempt: every clicked limb point with contact H, from all rows (ok or not), in pixels
    att = np.array([r["attempt_id"] for r in m]); arm, com = d["arm_px"], d["com_a_px"]
    px = {}
    for side, ct in (("click_a", d["ct_a"]), ("click_b", d["ct_b"])):
        p = d[side] * arm[:, None, None] + com[:, None, :]
        for i, j in zip(*np.where((ct == 0) & ~np.isnan(d[side][..., 0]))):
            px.setdefault(att[i], []).append(p[i, j])
    D["holds"] = [(np.unique(np.round(np.array(px[a]) / 2), axis=0) * 2 - com[i]) / arm[i]   # 2 px grid dedupe
                  for a, i in zip(att[ok], np.where(ok)[0])]
    # route holds clicked by a person on a clean wall frame (holdclick tool), normalized coords per video
    D["route"] = [None] * len(vid)
    rf = pathlib.Path("holds_route.json")
    if rf.exists():
        R = json.loads(rf.read_text(encoding="utf-8"))
        for n, i in enumerate(np.where(ok)[0]):
            if vid[n] in R:
                H, W = np.load(pathlib.Path("out") / f"{vid[n]}.npz")["hw"]
                pts = np.array([h[:2] for h in R[vid[n]]["holds"]]) * [W, H]
                D["route"][n] = (pts - com[i]) / arm[i]
    # whole hold regions (holdclick_regions.py): polygons in normalized coords per video -> row frame
    D["regions"] = [None] * len(vid)
    gf = pathlib.Path("holds_route_regions.json")
    if gf.exists():
        G = json.loads(gf.read_text(encoding="utf-8"))
        for n, i in enumerate(np.where(ok)[0]):
            if vid[n] in G:
                H, W = np.load(pathlib.Path("out") / f"{vid[n]}.npz")["hw"]
                D["regions"][n] = [(np.array(q) * [W, H] - com[i]) / arm[i] for q in G[vid[n]]]
    # spot each limb left in the previous move of the same attempt, in this row's coords (11/09, see back_last)
    att = {}
    for k, r in enumerate(m): att.setdefault(r["attempt_id"], []).append((int(r["from_frame"]), k))
    prev = {k: max([x for x in v if x[0] < f], default=(0, None))[1] for v in att.values() for f, k in v}
    D["back"] = []
    for i in np.where(ok)[0]:
        p = prev[i]
        D["back"].append({} if p is None else {int(l): (d["end_a"][p][l] * d["arm_px"][p] + d["com_a_px"][p] - d["com_a_px"][i]) / d["arm_px"][i]
                                               for l in np.where(d["moved"][p])[0]})
    if os.environ.get("HOLDS_ALL") == "1":            # realistic condition (11/11): every clicked hold of the problem, not only the
        D["holds"] = [h if r is None else r for h, r in zip(D["holds"], D["route"])]   # touched ones; rows without clicks keep the touched ones
    return D


def flag_feet(mv, ca, cb):
    """Feet that are flagged at the arrival of one move, in the broad observable sense (11/10, user): one hand moves
    and lands on a contact, this foot is off the wall at arrival, the other foot stays where it was on a contact.
    No judgement of intent: a leg stretched out as a counterweight and a foot simply taken off both count; how far
    and to which side the leg goes is left as numbers (flag_stats.py), so a narrower line can be drawn later.
    Not a flag: both feet off (cut loose), the other foot moving in the same move (changing footholds), both hands
    moving (a jump or the start). The sheet itself only labels 'in the air', never 'flag'.
    mv (4,) bool, ca / cb (4,) contact at A / B (cb only read for moved limbs) -> list of limb indices (2, 3)."""
    ce = np.where(mv, cb, ca)
    if mv[:2].sum() != 1 or not (mv[:2] & (cb[:2] < 2)).any(): return []
    return [f for f, o in ((2, 3), (3, 2)) if ce[f] == 2 and ce[o] < 2 and not mv[o]]


def back_last(cands, bp):
    """Candidates sending a limb back to the spot it left in the previous move go to the end of the list (user rule
    11/09). People do it in 1.4 % of test v2 rows; test v2 transformer hit@3 0.421 -> 0.419 (backtrack.py)."""
    back = lambda c: any(l in bp and np.linalg.norm(c[1][l] - bp[l]) < HIT for l in np.where(c[0])[0])
    return [c for c in cands if not back(c)] + [c for c in cands if back(c)]


def mirror(D, idx):
    """Left/right mirror of rows idx: flip x, swap limbs."""
    f = lambda a: a[idx][:, SWAP]
    ea, eb = f(D["ea"]).copy(), f(D["eb"]).copy(); ea[..., 0] *= -1; eb[..., 0] *= -1
    return dict(ea=ea, eb=eb, ca=f(D["ca"]), cb=f(D["cb"]), mv=f(D["mv"]))


def bank(D, idx):
    """Neighbour database: rows idx plus their mirrors."""
    m = mirror(D, idx)
    return {k: np.concatenate([D[k][idx], m[k]]) for k in ("ea", "eb", "ca", "cb", "mv")}


def key(ea):
    return ea - ea.mean(-2, keepdims=True)           # centre over the 4 limbs; works for (4,2) and (N,4,2)


def snap(cands, holds):
    """Move each target of a limb arriving on a hold (contact 0) to the nearest known hold within SNAP.
    A candidate with a hold arrival that has no known hold within SNAP is dropped (11/10): it would send a limb to
    another problem's hold or to bare wall while calling it a hold (33% of the transformer's top 10 before this).
    Wall (smear / palm) and air (flag) arrivals are free points and stay."""
    out = []
    for mv, tgt, ct in cands:
        t = tgt.copy(); known = True
        for l in np.where(mv & (ct == 0))[0]:
            dist = np.linalg.norm(holds - t[l], axis=1)
            if dist.min() < SNAP: t[l] = holds[dist.argmin()]
            else: known = False
        if known: out.append((mv, t, ct))
    return out


def same_spot(a, b, regions=None):
    """Two limb targets are the same place: within HIT, or (regions given) on the same hold region. A hold is 0.44 arm
    long (median) and has several click points, so two points of one hold are often further apart than HIT (11/12)."""
    if np.linalg.norm(a - b) < HIT: return True
    if regions is None: return False
    h = which_hold(a, regions); return h >= 0 and h == which_hold(b, regions)


def dedupe(cands, k, regions=None):
    """Drop a candidate that repeats an earlier one: same limbs, every target within HIT of the earlier target or, with
    regions (hold polygons of this row), on the same hold. regions=None is the rule used up to 11/11."""
    out, hid = [], []
    for mv, tgt, ct in cands:
        h = np.array([which_hold(tgt[l], regions) for l in np.where(mv)[0]]) if regions is not None else None
        dup = False
        for (m2, t2, _), h2 in zip(out, hid):
            if not (mv == m2).all(): continue
            near = np.linalg.norm(tgt[mv] - t2[mv], axis=1) < HIT
            if h is not None: near = near | ((h >= 0) & (h == h2))
            if near.all(): dup = True; break
        if dup: continue
        out.append((mv, tgt, ct)); hid.append(h)
        if len(out) == k: break
    return out


def knn_cands(B, ea, ca):
    d = np.linalg.norm(key(B["ea"]) - key(ea)[None], axis=2).sum(1) + LAM * (B["ca"] != ca).sum(1)
    cands = []
    for j in np.argsort(d)[:NN]:
        mv = B["mv"][j]
        if not mv.any(): continue
        cands.append((mv, ea + (B["eb"][j] - B["ea"][j]), B["cb"][j]))
    return cands


def kde_cands(B, ea, ca, holds, sigma=0.25):
    """Score every (limb, hold) by how many of the NN neighbours' single-limb targets land near it (Gaussian kernel).
    Multi-limb and wall/air-arrival neighbours stay as their own (snapped) candidates, scored 1 each."""
    d = np.linalg.norm(key(B["ea"]) - key(ea)[None], axis=2).sum(1) + LAM * (B["ca"] != ca).sum(1)
    hold_score, others = np.zeros((4, len(holds))), []
    for j in np.argsort(d)[:NN]:
        mv, t, ct = B["mv"][j], ea + (B["eb"][j] - B["ea"][j]), B["cb"][j]
        if mv.sum() == 1 and ct[mv][0] == 0:
            l = np.where(mv)[0][0]
            hold_score[l] += np.exp(-np.sum((holds - t[l]) ** 2, 1) / (2 * sigma ** 2))
        elif mv.any():
            others.append((1.0, (mv, t, ct)))
    hc = []
    for l, h in zip(*np.unravel_index(np.argsort(-hold_score, axis=None)[:3 * max(KS)], hold_score.shape)):
        mv = np.zeros(4, bool); mv[l] = True; t = ea.copy(); t[l] = holds[h]; ct = np.zeros(4, int)
        hc.append((hold_score[l, h], (mv, t, ct)))
    return [c for _, c in sorted(hc + snap_scored(others, holds), key=lambda x: -x[0])]


def snap_scored(sc, holds):
    return [(w, c) for w, c in zip([w for w, _ in sc], snap([c for _, c in sc], holds))]


def prior_cands(B, ea, ca):
    sets, cnt = np.unique(B["mv"], axis=0, return_counts=True)
    cands = []
    for s in sets[np.argsort(-cnt)]:
        if not s.any(): continue
        rows = (B["mv"] == s).all(1)
        delta = np.median(B["eb"][rows] - B["ea"][rows], 0)
        ct = np.array([np.bincount(B["cb"][rows][:, l]).argmax() for l in range(4)])
        cands.append((s, ea + delta, ct))
    return cands


def score(D, q, B, gen, holds=False, hkey="holds"):
    """Per query: rank of first hit (inf if none) and contact correctness of the best same-limb-set candidate."""
    ranks, ct_ok = [], []
    for i in q:
        if gen is kde_cands:
            cands = dedupe(gen(B, D["ea"][i], D["ca"][i], D[hkey][i]), max(KS))
        else:
            cands = gen(B, D["ea"][i], D["ca"][i])
            cands = dedupe(snap(cands, D[hkey][i]) if holds else cands, max(KS))
        r, c = np.inf, None
        for n, (mv, tgt, ct) in enumerate(cands):
            if not (mv == D["mv"][i]).all(): continue
            if c is None: c = (ct[mv] == D["cb"][i][mv]).mean()
            if (np.linalg.norm(tgt[mv] - D["eb"][i][mv], axis=1) < HIT).all():
                r = n; break
        ranks.append(r); ct_ok.append(np.nan if c is None else c)
    return np.array(ranks), np.array(ct_ok)


def poly_dist(p, poly):
    """0 inside the polygon, else the distance to its edges."""
    a, b = poly, np.roll(poly, -1, 0); ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    d = np.linalg.norm(a + t[:, None] * ab - p, axis=1).min()
    cross = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    xint = a[:, 0] + (p[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1])
    return 0.0 if (cross & (p[0] < xint)).sum() % 2 else d


def region_point(poly, p):
    """p if inside the polygon, else the nearest point on its edges."""
    if poly_dist(p, poly) == 0: return p
    a, b = poly, np.roll(poly, -1, 0); ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    q = a + t[:, None] * ab
    return q[np.linalg.norm(q - p, axis=1).argmin()]


def which_hold(p, polys):
    d = np.array([poly_dist(p, q) for q in polys]); j = int(d.argmin())
    return j if d[j] <= HIT else -1


def neighbours(B, ea, ca, polys, sigma=0.25):
    """What the NN nearest stances did next: hs (4, holds) kernel score of single-limb hold arrivals per hold region,
    free {(limb, contact): [targets]} of single-limb wall/air arrivals, multi {(mv, holds, contacts): [targets]}."""
    d = np.linalg.norm(key(B["ea"]) - key(ea)[None], axis=2).sum(1) + LAM * (B["ca"] != ca).sum(1)
    hs, free, multi = np.zeros((4, len(polys))), {}, {}
    for j in np.argsort(d)[:NN]:
        mv, t, ct = B["mv"][j], ea + (B["eb"][j] - B["ea"][j]), B["cb"][j]
        if mv.sum() == 1:
            l = int(np.where(mv)[0][0])
            if ct[l] == 0:
                hs[l] += np.exp(-np.array([poly_dist(t[l], q) for q in polys]) ** 2 / (2 * sigma ** 2))
            else:
                free.setdefault((l, int(ct[l])), []).append(t[l])
        elif mv.any():
            hid = np.full(4, -1)
            for l in np.where(mv & (ct == 0))[0]:
                hid[l] = int(np.argmin([poly_dist(t[l], q) for q in polys]))
            k = (tuple(mv), tuple(hid), tuple(ct * mv))
            multi.setdefault(k, []).append(t)
    return hs, free, multi


def region_cands(B, ea, ca, polys, sigma=0.25):
    """Candidates over whole hold regions and the whole wall.
    Hold arrival: every (limb, hold) scored by neighbour targets near the hold region (0 inside it).
    Wall/air arrival: neighbour targets kept as free points, scored by how many same-limb same-contact targets are nearby.
    Multi-limb: grouped by (limbs, holds), scored by count. Each candidate = (mv, target, contact, hold id per limb)."""
    hs, free, multi = neighbours(B, ea, ca, polys, sigma)
    cen = np.array([q.mean(0) for q in polys])
    out = []
    for l, h in zip(*np.nonzero(hs > 1e-3)):
        mv = np.zeros(4, bool); mv[l] = True; tg = ea.copy(); tg[l] = cen[h]; hid = np.full(4, -1); hid[l] = h
        out.append((hs[l, h], (mv, tg, np.zeros(4, int), hid)))
    for (l, c), pts in free.items():
        pts = np.array(pts)
        dens = np.exp(-((pts[:, None] - pts[None]) ** 2).sum(-1) / (2 * sigma ** 2)).sum(1)
        for p_, sc in zip(pts, dens):
            mv = np.zeros(4, bool); mv[l] = True; tg = ea.copy(); tg[l] = p_; ct = np.zeros(4, int); ct[l] = c
            out.append((sc, (mv, tg, ct, np.full(4, -1))))
    for (mv, hid, ct), ts in multi.items():
        mv, hid, ct = np.array(mv), np.array(hid), np.array(ct); tg = np.mean(ts, 0)
        for l in np.where(hid >= 0)[0]: tg[l] = cen[hid[l]]
        out.append((float(len(ts)), (mv, tg, ct, hid)))
    out.sort(key=lambda x: -x[0]); res = []
    for _, (mv, tg, ct, hid) in out:                       # dedupe: same limbs, same holds, free points within WALL_TOL
        if any((mv == m2).all() and (hid == h2).all() and (ct == c2).all() and
               all(hid[l] >= 0 or np.linalg.norm(tg[l] - t2[l]) < WALL_TOL for l in np.where(mv)[0])
               for m2, t2, c2, h2 in res):
            continue
        res.append((mv, tg, ct, hid))
        if len(res) == max(KS): break
    return res


def region_hit(D, i, cand):
    mv, tg, ct, hid = cand
    if not (mv == D["mv"][i]).all(): return False
    for l in np.where(mv)[0]:
        truth = D["cb"][i][l]
        if truth == 0:
            if ct[l] != 0 or hid[l] < 0 or hid[l] != which_hold(D["eb"][i][l], D["regions"][i]): return False
        elif ct[l] != truth or np.linalg.norm(tg[l] - D["eb"][i][l]) > WALL_TOL:
            return False
    return True


def score_regions(D, q, B):
    ranks, ct_ok = [], []
    for i in q:
        cands = region_cands(B, D["ea"][i], D["ca"][i], D["regions"][i])
        r = next((n for n, c in enumerate(cands) if region_hit(D, i, c)), np.inf)
        same = [c for c in cands if (c[0] == D["mv"][i]).all()]
        ranks.append(r); ct_ok.append((same[0][2][D["mv"][i]] == D["cb"][i][D["mv"][i]]).mean() if same else np.nan)
    return np.array(ranks), np.array(ct_ok)


def boot(vals, vids, rng, n=1000):
    u = np.unique(vids); g = [np.where(vids == v)[0] for v in u]
    s = [vals[np.concatenate([g[j] for j in rng.integers(0, len(u), len(u))])].mean() for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])


def report(name, ranks, ct, vids, rng):
    out = [name]
    for k in KS:
        hit = (ranks < k).astype(float); lo, hi = boot(hit, vids, rng)
        out.append(f"  hit@{k}: {hit.mean():.3f}  (95% CI {lo:.3f}-{hi:.3f})")
    out.append(f"  arrival contact acc (best same-limb-set candidate): {np.nanmean(ct):.3f}")
    return out


def main():
    D = load(); rng = np.random.default_rng(0)
    tr = np.where(D["train"])[0]; te = np.where(D["test"])[0]
    out = [f"ok rows {len(D['vid'])}, train(+val) {len(tr)} rows / {len(set(D['vid'][tr]))} videos, "
           f"test {len(te)} rows / {len(set(D['vid'][te]))} videos (TEST=v1: test_videos.txt, else test_v2_videos.txt)",
           f"hit = same moved-limb set and every target within {HIT} arm; kNN lambda {LAM}, {NN} neighbours, mirror on", ""]
    B = bank(D, tr)
    r, _ = score(D, tr[:50], B, knn_cands)            # self-check: a query inside the bank finds its own move first
    assert (r == 0).mean() > 0.9, f"self-check failed: {(r == 0).mean():.2f}"
    nh = np.array([len(h) for h in D["holds"]])[te]
    out.append(f"'+ holds' = targets snapped to the attempt's own clicked hold points (median {np.median(nh):.0f} per attempt). "
               "Optimistic: only holds this climber touched; the A wall has ~150.")
    for name, gen in (("prior (limb-set frequency + median displacement)", prior_cands), ("kNN", knn_cands)):
        for h in (False, True):
            r, c = score(D, te, B, gen, holds=h)
            out += report(name + (" + holds" if h else ""), r, c, D["vid"][te], rng)
    r, c = score(D, te, B, kde_cands)
    out += report("kNN hold-density (score each hold by neighbour targets nearby)", r, c, D["vid"][te], rng)
    rt = np.array([i for i in te if D["route"][i] is not None])
    if len(rt):
        nr = np.array([len(D["route"][i]) for i in rt])
        out += ["", f"route holds clicked by hand: {len(rt)} test rows / {len(set(D['vid'][rt]))} videos, "
                    f"median {np.median(nr):.0f} holds per problem (camera-moving test video excluded)"]
        single = D["mv"][rt].sum(1) == 1
        tohold = np.array([(D["cb"][i][D["mv"][i]] == 0).all() for i in rt])
        for name, hk in (("touched holds (as before)", "holds"), ("route holds (clicked)", "route")):
            r, c = score(D, rt, B, kde_cands, hkey=hk)
            out += report(f"kNN hold-density, {name}", r, c, D["vid"][rt], rng)
            m = single & tohold
            out.append(f"  single limb to hold ({m.sum()} rows): hit@1 {(r[m] < 1).mean():.2f} hit@3 {(r[m] < 3).mean():.2f} hit@10 {(r[m] < 10).mean():.2f}")
    rg = np.array([i for i in te if D["regions"][i] is not None])
    if len(rg):
        out += ["", f"WHOLE HOLDS + WHOLE WALL ({len(rg)} test rows / {len(set(D['vid'][rg]))} videos, "
                    f"median {np.median([len(D['regions'][i]) for i in rg]):.0f} route holds as regions)",
                f"  hold arrival = same hold (limb anywhere on the hold region); wall/air arrival = same contact type within {WALL_TOL} arm"]
        r, c = score_regions(D, rg, B)
        out += report("kNN whole-hold + wall candidates", r, c, D["vid"][rg], rng)
        mvn = D["mv"][rg].sum(1); arr = [D["cb"][i][D["mv"][i]] for i in rg]
        for name, m in (("single limb -> hold", (mvn == 1) & np.array([a[0] == 0 for a in arr])),
                        ("single limb -> wall", (mvn == 1) & np.array([a[0] == 1 for a in arr])),
                        ("single limb -> air", (mvn == 1) & np.array([a[0] == 2 for a in arr])),
                        ("multi-limb", mvn > 1)):
            out.append(f"  {name:20s} {m.sum():3d} rows: hit@1 {(r[m] < 1).mean():.2f} hit@3 {(r[m] < 3).mean():.2f} hit@10 {(r[m] < 10).mean():.2f}")
    out += ["", "learning curve (kNN hold-density, hit@10 on the fixed test, 5 random video subsets each)"]
    vids = np.array(sorted(set(D["vid"][tr])))
    for frac in (0.25, 0.5, 0.75, 1.0):
        hs = []
        for s in range(5 if frac < 1 else 1):
            pick = np.random.default_rng(s).choice(vids, max(1, int(round(frac * len(vids)))), replace=False)
            idx = tr[np.isin(D["vid"][tr], pick)]
            r, _ = score(D, te, bank(D, idx), kde_cands)
            hs.append((r < 10).mean())
        out.append(f"  {int(frac * 100):3d}% ({int(round(frac * len(vids)))} videos): hit@10 {np.mean(hs):.3f} +- {np.std(hs):.3f}")
    pathlib.Path("knn_result.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
