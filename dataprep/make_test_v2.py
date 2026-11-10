"""Test set v2 (rules agreed 11/09, fixed before any model is scored on it).

Why: the frozen random test (13 videos) holds 39% fall-attempt rows (10% overall); recall against moves that led to a
fall is weak evidence. v2 scores only completed (top) attempts and keeps whole problems out of training.

Rules
1. Scored videos: attempt ended at the top (majority end_type of its rows), problem holds clicked (route holds +
   regions; camera fixed, the click tool drops moving cameras), at least 5 ok_label rows. prep moves are not scored.
2. Unit = problem group from group_problems.py (run/problems.json). A chosen group goes to test whole: its non-top
   videos are dropped from training too but not scored.
3. Spread: at most MAX_PER_WALL test problems per wall group.
4. Size and coverage: at least MIN_VIDEOS scored videos and MIN_ROWS scored rows; at least MIN_TYPE rows whose moving
   limb arrives on the wall and MIN_TYPE arriving in the air (flag); labeler mix close to the pool's.
5. Search: SEEDS random group orders, greedy fill; keep the order with the best score (coverage first, then labeler
   mix, then size closest to target). Deterministic; the chosen seed is written out.

Usage (label-pose dir): python -I make_test_v2.py   -> run/test_v2_videos.txt (scored), run/test_v2_excluded.txt
(every video in a test problem, drop from all training), run/test_v2_summary.txt
"""
import csv, json, pathlib, collections, numpy as np

MIN_VIDEOS, MIN_ROWS, MIN_TYPE, MAX_PER_WALL, SEEDS = 40, 450, 30, 2, 3000
RUN = pathlib.Path("run")
SHEET = "https://docs.google.com/spreadsheets/d/1DrtEjF5Be4kNSKaUh7mjh9jJn1mb4IGf1TezljixKh0/export?format=csv&gid=1429034429"


def main():
    import urllib.request, io
    sheet = {r["row_id"]: r for r in csv.DictReader(io.StringIO(urllib.request.urlopen(SHEET).read().decode("utf-8")))}
    rows = [r for r in csv.DictReader(open(RUN / "moves.csv", encoding="utf-8")) if r["ok_label"] == "True"]
    P = json.loads((RUN / "problems.json").read_text(encoding="utf-8"))["videos"]
    byv = collections.defaultdict(list)
    for r in rows: byv[r["video_id"]].append(r)
    end = {v: collections.Counter(sheet[r["row_id"]]["end_type"] for r in rs).most_common(1)[0][0] for v, rs in byv.items()}
    worker = {v: sheet[rs[0]["row_id"]]["worker"] for v, rs in byv.items()}
    scored_rows = {v: [r for r in rs if r["move_type"] != "prep"] for v, rs in byv.items()}

    def arrive(r, c):                                        # a moving limb arrives with contact c (W wall / A air)
        mv = [sheet[r["row_id"]][k] == "TRUE" for k in ("lh", "rh", "lf", "rf")]
        return any(m and r["b_ct"][l] == c for l, m in enumerate(mv))

    eligible = {v for v in byv if v in P and end[v] == "top" and len(byv[v]) >= 5}
    groups = collections.defaultdict(list)
    for v in P: groups[P[v]["problem"]].append(v)
    cand = sorted(g for g, vs in groups.items() if any(v in eligible for v in vs))
    pool_mix = collections.Counter(worker[v] for v in eligible)
    stat = lambda vs: (len(vs), sum(len(scored_rows[v]) for v in vs),
                       sum(arrive(r, "W") for v in vs for r in scored_rows[v]), sum(arrive(r, "A") for v in vs for r in scored_rows[v]))

    def score(chosen):
        vs = [v for g in chosen for v in groups[g] if v in eligible]
        nv, nr, nw, na = stat(vs)
        cover = min(nw, MIN_TYPE) + min(na, MIN_TYPE)                  # coverage first
        mix = collections.Counter(worker[v] for v in vs)
        dev = sum(abs(mix[w] / max(nv, 1) - pool_mix[w] / len(eligible)) for w in pool_mix)
        return (cover, -round(dev, 3), -abs(nr - MIN_ROWS)), vs, (nv, nr, nw, na), dev

    best = None
    for seed in range(SEEDS):
        order = list(np.random.default_rng(seed).permutation(cand)); chosen, per_wall = [], collections.Counter()
        for g in order:
            w = P[groups[g][0]]["wall"]
            if per_wall[w] >= MAX_PER_WALL: continue
            chosen.append(g); per_wall[w] += 1
            nv, nr, _, _ = stat([v for c in chosen for v in groups[c] if v in eligible])
            if nv >= MIN_VIDEOS and nr >= MIN_ROWS: break
        s = score(chosen)
        if best is None or s[0] > best[0][0]: best = (s, seed, chosen)
    (key, vs, (nv, nr, nw, na), dev), seed, chosen = best
    excluded = sorted(v for g in chosen for v in groups[g])
    (RUN / "test_v2_videos.txt").write_text("\n".join(sorted(vs)) + "\n")
    (RUN / "test_v2_excluded.txt").write_text("\n".join(excluded) + "\n")
    mix = collections.Counter(worker[v] for v in vs)
    out = [f"test v2 (seed {seed} of {SEEDS}): {len(chosen)} problems on {len({P[groups[g][0]]['wall'] for g in chosen})} walls",
           f"scored: {nv} top videos, {nr} rows (prep excluded); wall arrivals {nw}, air/flag arrivals {na}",
           f"dropped from training: {len(excluded)} videos ({len(excluded) - nv} non-top or ineligible videos of the same problems)",
           f"labeler mix test {dict(mix)} vs eligible pool {dict(pool_mix)} (abs share diff sum {dev:.2f})",
           f"eligible pool: {len(eligible)} top videos with clicked problem holds and >= 5 rows, {len(cand)} problems",
           f"old random test overlap: {len(set(vs) & set((RUN / 'test_videos.txt').read_text().split()))} videos"]
    (RUN / "test_v2_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))


if __name__ == "__main__":
    main()
