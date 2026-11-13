"""Is there an efficiency signal in the labelled attempts? Go / no-go for a value (cost-to-go) model (11/11).

1. Same problem, several completed attempts: how much do move counts and time differ?
2. Completed vs fallen attempts: pace, and slowing before the fall.
3. Can "time / limb moves left to the top" be predicted from the stance beyond plain distance to the top?
   Ridge, 5-fold over problems (a video without a problem group is its own group).

Input: run/sheet/sheet_1111.csv (label sheet, done rows; cached 11/11), run/problems.json, run/moves.npz + moves.csv.
Usage (from run/, R = <repo>; numpy only): PYTHONPATH=$R/src python $R/experiments/1111_efficiency-from-data/value_diag.py  -> run/value_diag.txt
ponytail: ridge + pairwise products only; a stronger learner if the linear answer is borderline.
"""
import csv, json, collections, itertools, pathlib, numpy as np, knn

out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

LIMBS = ("lh", "rh", "lf", "rf")
S = [r for r in csv.DictReader(open("sheet/sheet_1111.csv", encoding="utf-8")) if r["status"] == "done"]
prob = {v: x["problem"] for v, x in json.load(open("problems.json", encoding="utf-8"))["videos"].items()}
att = collections.defaultdict(list)
for r in S: att[r["attempt_id"]].append(r)
A = {}
for a, rs in att.items():
    rs.sort(key=lambda r: int(r["from_frame"])); mv = [r for r in rs if r["move_type"] != "prep"]
    if not mv: continue
    fps = float(rs[0]["fps"]); n = lambda ks: sum(r[k] == "TRUE" for r in mv for k in ks)
    A[a] = dict(vid=rs[0]["video_id"], prob=prob.get(rs[0]["video_id"]), end=rs[-1]["end_type"], worker=rs[0]["worker"], rows=len(mv),
                limb=n(LIMBS), hand=n(LIMBS[:2]), foot=n(LIMBS[2:]), sec=(int(mv[-1]["to_frame"]) - int(mv[0]["from_frame"])) / fps,
                dur=[int(r["n_frames"]) / fps for r in mv])
KEYS = ("rows", "limb", "hand", "foot", "sec")
q = lambda x: f"median {np.median(x):.2f} (25-75%: {np.percentile(x, 25):.2f}-{np.percentile(x, 75):.2f})"

P("== 1. same problem, several completed attempts ==")
top = collections.defaultdict(list)
for x in A.values():
    if x["end"] == "top" and x["prob"]: top[x["prob"]].append(x)
G = {p: xs for p, xs in top.items() if len(xs) >= 2}
P(f"attempts {len(A)} by end {dict(collections.Counter(x['end'] for x in A.values()))}; completed with a problem group "
  f"{sum(len(v) for v in top.values())}; problems with >= 2 completed attempts {len(G)} ({sum(len(v) for v in G.values())} attempts)")
P("spread inside a problem = (max - min) / mean")
for k in KEYS:
    sp = np.array([(max(x[k] for x in xs) - min(x[k] for x in xs)) / np.mean([x[k] for x in xs]) for xs in G.values()])
    P(f"  {k:5s} {q(sp)}, problems with spread >= 0.2: {np.mean(sp >= 0.2):.2f}, >= 0.5: {np.mean(sp >= 0.5):.2f}")
P("pairs of attempts on one problem, relative difference |a - b| / mean, split by labeler (move counts depend on how a labeler cuts moves)")
pr = [(x, y) for xs in G.values() for x, y in itertools.combinations(xs, 2)]
for name, sel in (("same labeler", [p for p in pr if p[0]["worker"] == p[1]["worker"]]), ("different labelers", [p for p in pr if p[0]["worker"] != p[1]["worker"]])):
    P(f"  {name}: {len(sel)} pairs; " + "; ".join(f"{k} {np.median([abs(x[k] - y[k]) / ((x[k] + y[k]) / 2) for x, y in sel]):.2f}" for k in KEYS))
same = [p for p in pr if p[0]["worker"] == p[1]["worker"]]
if same:
    dh = np.array([x["hand"] - y["hand"] for x, y in same]); ds = np.array([x["sec"] - y["sec"] for x, y in same])
    P(f"  same labeler pairs: hand moves differ by 0: {np.mean(dh == 0):.2f}, by 1: {np.mean(abs(dh) == 1):.2f}, by >= 2: {np.mean(abs(dh) >= 2):.2f}; "
      f"corr(hand move difference, time difference) {np.corrcoef(dh, ds)[0, 1]:.2f}")
P("problems with the most completed attempts (hand moves / seconds per attempt):")
for p, xs in sorted(G.items(), key=lambda g: -len(g[1]))[:8]:
    P(f"  {p}: hands {sorted(x['hand'] for x in xs)}  sec {sorted(round(x['sec']) for x in xs)}")

P("\n== 2. completed vs fallen ==")
for e in ("top", "fall", "cut"):
    xs = [x for x in A.values() if x["end"] == e and x["limb"]]
    P(f"  {e:4s} {len(xs)} attempts: seconds per limb move {q([x['sec'] / x['limb'] for x in xs])}; hand moves {q([x['hand'] for x in xs])}")
both = [(np.median([x["sec"] / x["limb"] for x in xs if x["end"] == "top"]), np.median([x["sec"] / x["limb"] for x in xs if x["end"] == "fall"]))
        for xs in (lambda g: [v for v in g.values()])(collections.defaultdict(list, {p: [x for x in A.values() if x["prob"] == p and x["limb"]] for p in set(prob.values())}))
        if {"top", "fall"} <= {x["end"] for x in xs}]
if both:
    b = np.array(both); P(f"  problems with both a completed and a fallen attempt: {len(b)}; pace fall / top {q(b[:, 1] / b[:, 0])}")
for e in ("top", "fall"):
    r = [np.median(x["dur"][-2:]) / np.median(x["dur"][:-2]) for x in A.values() if x["end"] == e and len(x["dur"]) >= 6]
    P(f"  {e}: duration of the last 2 moves / earlier moves {q(r)} ({len(r)} attempts)")

P("\n== 3. time / limb moves left to the top, predicted from the stance (completed attempts) ==")
d = np.load("moves.npz"); m = list(csv.DictReader(open("moves.csv", encoding="utf-8"))); ok = knn.ok_rows(d); D = knn.load()
rid = [r["row_id"] for r, o in zip(m, ok) if o]; sheet = {r["row_id"]: r for r in S}
left = {}                                                            # row_id -> (seconds left, limb moves left) at stance A
for a, rs in att.items():
    if a not in A or A[a]["end"] != "top": continue
    fps = float(rs[0]["fps"]); endf = int(rs[-1]["to_frame"]); n = [sum(r[k] == "TRUE" for k in LIMBS) for r in rs]
    for j, r in enumerate(rs): left[r["row_id"]] = ((endf - int(r["from_frame"])) / fps, sum(n[j:]))
X, Y, grp = [], [], []
for i, r in enumerate(rid):
    if r not in left: continue
    H, ea, ca = D["holds"][i], D["ea"][i], D["ca"][i]; t = H[H[:, 1].argmin()]; hd = ea[:2]      # y is down; t = highest touched hold
    base = [-t[1], (hd[:, 1] - t[1]).mean(), (hd[:, 1] - t[1]).min(), np.linalg.norm(hd - t, axis=1).min()]
    above = [(H[:, 1] < hd[:, 1].min() - 0.1).sum()]                # touched holds above the higher hand (future knowledge: optimistic)
    stance = list(ea.ravel()) + list(np.eye(3)[ca].ravel()) + [t[0]]
    X.append(base + above + stance); Y.append(left[r]); grp.append(prob.get(D["vid"][i], D["vid"][i]))
X = np.nan_to_num(np.array(X, float)); Y = np.array(Y); grp = np.array(grp)
P(f"rows {len(X)}, groups {len(set(grp))}; seconds left {q(Y[:, 0])}, limb moves left {q(Y[:, 1])}")
gs = sorted(set(grp)); np.random.default_rng(0).shuffle(gs); fold = np.array([gs.index(g) % 5 for g in grp])


def cv(F, y, alpha):
    pred = np.zeros(len(y))
    for f in range(5):
        tr, te = fold != f, fold == f; mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        Z = (F[tr] - mu) / sd; w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y[tr] - y[tr].mean()))
        pred[te] = (F[te] - mu) / sd @ w + y[tr].mean()
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(), np.abs(y - pred).mean(), pred


quad = lambda F: np.hstack([F] + [F[:, [i]] * F[:, i:] for i in range(F.shape[1])])
SETS = (("distance to the top (4 numbers)", X[:, :4], 10), ("+ touched holds above the hands", X[:, :5], 10), ("+ stance (limb positions, contacts)", X, 10),
        ("+ stance, with pairwise products", quad(X), 300), ("stance only, no distance", X[:, 5:], 10))
for ti, tn in enumerate(("seconds left", "limb moves left")):
    y = Y[:, ti]; P(f"  target: {tn} (guessing the mean: MAE {np.abs(y - y.mean()).mean():.2f})")
    res = {}
    for name, F, al in SETS:
        r2, mae, res[name] = cv(F, y, al); P(f"    {name:38s} R2 {r2:.3f}  MAE {mae:.2f}")
    # what is left after distance: does the stance explain the residual of the distance-only model?
    e = y - res[SETS[1][0]]; r2, mae, _ = cv(X[:, 5:], e, 10)
    P(f"    residual of the distance + holds model explained by the stance: R2 {r2:.3f}")

P("\n== 4. duration of one move, predicted from the move (all done attempts, prep excluded) ==")
wk = sorted({r["worker"] for r in S}); X, y, grp = [], [], []
for i, r in enumerate(rid):
    s = sheet[r]
    if s["move_type"] == "prep" or int(s["n_frames"]) <= 0: continue
    ea, eb, mv, ca, cb = np.nan_to_num(D["ea"][i]), np.nan_to_num(D["eb"][i]), D["mv"][i], D["ca"][i], D["cb"][i]
    if not mv.any(): continue
    dl = np.linalg.norm(eb - ea, axis=1) * mv; H = D["holds"][i]; t = H[H[:, 1].argmin()]
    ctl = [float(w == s["worker"]) for w in wk] + [mv.sum(), mv[:2].sum(), mv[2:].sum()]                 # labeler, how many limbs
    geo = [dl.max(), dl.max() ** 2, ((ea - eb)[:, 1] * mv).max(), (cb[mv] == 1).sum(), (cb[mv] == 2).sum(), (ca == 0).sum(), (ca == 2).sum(),
           ea[:2, 1].min() - ea[2:, 1].max(), abs(ea[:2, 0].mean() - ea[2:, 0].mean()), -t[1], np.linalg.norm(eb[:2] - t, axis=1).min()]
    X.append(ctl + geo); y.append(np.log(int(s["n_frames"]) / float(s["fps"]))); grp.append(prob.get(D["vid"][i], D["vid"][i]))
X = np.array(X, float); y = np.array(y); grp = np.array(grp); nc = len(wk) + 3
gs = sorted(set(grp)); np.random.default_rng(0).shuffle(gs); fold = np.array([gs.index(g) % 5 for g in grp])
P(f"rows {len(y)}; duration median {np.exp(np.median(y)):.2f} s (25-75%: {np.exp(np.percentile(y, 25)):.2f}-{np.exp(np.percentile(y, 75)):.2f}); target = log seconds")
for name, F, al in (("labeler + number of limbs moved", X[:, :nc], 10), ("+ move geometry (length, height gain, contacts, stance)", X, 10), ("+ geometry, pairwise products", quad(X), 300)):
    r2, mae, _ = cv(F, y, al); P(f"    {name:55s} R2 {r2:.3f}")
pathlib.Path("value_diag.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
