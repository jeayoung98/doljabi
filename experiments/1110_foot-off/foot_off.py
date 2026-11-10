"""Foot-off predictor (11/10): when one hand moves and lands, is a foot taken off in that same move, and which one?
The transformer cannot tell (test v2: catches 3 of 32, wrongly takes a foot off on 72 other rows), so this is a small
model of its own. Flagging proper (a foot taken off to keep balance) is a subset of foot-off and is not judged here.

Rows   = real moves where exactly one hand moves and lands on a contact (hold or wall).
Target = knn.flag_feet on a foot that moved in this row: 0 none, 1 the foot on the side opposite the moving hand,
         2 the foot on the hand's side. Left-hand moves are mirrored so the moving hand is always the right one.
         A foot that was already off at A is an input (its contact is "air"), not a target.
Input  = the four limb ends and their contacts at A, the hand's target and displacement, target relative to each
         foot, foot spread. Arm units around the COM of A. No pose joints (so rows with a doubtful pose stay in).
Models = softmax regression and a one-hidden-layer MLP (torch, full batch), mean of SEEDS runs.
Scores = 5-fold over videos (every row scored once by a model that never saw its video) and the fixed test v2 split:
         AUC of "some foot comes off", and at the threshold that flags as many rows as really have one
         (so precision = recall): how many are caught, how many of those name the right foot.
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1110_foot-off/foot_off.py   -> run/foot_off.txt
"""
import zlib, numpy as np, torch, knn

import os
SEEDS, EPOCHS, FOLDS = 3, 400, 5
COMPACT = os.environ.get("HF") == "compact"            # hold features: a few targeted numbers instead of the grids


def hold_feats(P, ea, t):
    """Where the holds are (P (n, 2), same frame as ea): counts (capped at 3) in a 5 x 4 grid around the COM of A and
    in a 5 x 3 grid below the hand's target (where the feet would want to go), and for each foot the distance to its
    two nearest holds (the first is usually the hold it stands on)."""
    if COMPACT:      # 6 numbers instead of 39 (132 positives overfit the grid): footholds on offer under the target, and near each foot
        q = P - t; under = [((q[:, 1] > 1.2) & (q[:, 1] < 3.2) & (q[:, 0] > a) & (q[:, 0] <= b)).sum() for a, b in ((-1.2, 0), (0, 1.2))]
        dist = [np.linalg.norm(P - ea[f], axis=1) for f in (2, 3)]
        return np.r_[np.minimum(under, 3), [min(((x > knn.HIT) & (x < 1.0)).sum(), 3) for x in dist], [np.r_[np.sort(x[x > knn.HIT]), 9][0] for x in dist]]
    g1 = np.histogram2d(P[:, 0], P[:, 1], bins=[np.linspace(-2.5, 2.5, 6), np.linspace(-0.5, 3.5, 5)])[0].ravel()
    q = P - t
    g2 = np.histogram2d(q[:, 0], q[:, 1], bins=[np.linspace(-2.5, 2.5, 6), np.linspace(0.5, 3.5, 4)])[0].ravel()
    near = [np.r_[np.sort(np.linalg.norm(P - ea[f], axis=1)), 9, 9][:2] for f in (2, 3)]
    return np.r_[np.minimum(g1, 3), np.minimum(g2, 3), np.ravel(near)]


def table(D, J=None, H=None):
    """(row index, X, y) for the single-hand landing moves. J (N, 25, 3) = pose joints of A: adds hip and shoulder
    centres, and the hand's target and both feet relative to the hips (POSE=1). H = per-row hold points
    (HOLDS=touched: holds the attempt touched; HOLDS=route: every hold of the problem, clicked): adds hold_feats;
    rows without a hold list are dropped."""
    idx, X, Y = [], [], []
    for i in range(len(D["mv"])):
        mv, ca, cb, ea, eb = D["mv"][i], D["ca"][i], D["cb"][i], D["ea"][i], D["eb"][i]
        if H is not None and (H[i] is None or not len(H[i])): continue
        if not ((ca < 3).all() and (cb < 3).all()) or mv[:2].sum() != 1: continue
        h = int(np.where(mv[:2])[0][0])
        if cb[h] >= 2: continue
        off = [f for f in knn.flag_feet(mv, ca, cb) if mv[f]]
        if h == 0:                                                      # mirror: the moving hand becomes the right hand
            p = [1, 0, 3, 2]; ea, eb, ca = ea[p] * [-1, 1], eb[p] * [-1, 1], ca[p]; off = [5 - f for f in off]
        t = eb[1]; oh = np.eye(3)[ca].ravel()
        x = np.r_[ea.ravel(), oh, t, t - ea[1], np.linalg.norm(t - ea[1]), t - ea[2], t - ea[3], ea[3] - ea[2]]
        if J is not None:
            sg = [-1, 1] if h == 0 else [1, 1]; hip, sh = J[i][[11, 12], :2].mean(0) * sg, J[i][[5, 6], :2].mean(0) * sg
            x = np.r_[x, hip, sh, t - hip, ea[2] - hip, ea[3] - hip]
        if H is not None: x = np.r_[x, hold_feats(np.asarray(H[i]) * ([-1, 1] if h == 0 else [1, 1]), ea, t)]
        X.append(x)
        Y.append(0 if not off else off[0] - 1); idx.append(i)           # 1 = foot 2 (opposite the hand), 2 = foot 3
    return np.array(idx), np.array(X, np.float32), np.array(Y)


def fit_predict(Xtr, ytr, Xte, hidden, seed):
    torch.manual_seed(seed); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    a, b = torch.tensor((Xtr - mu) / sd), torch.tensor((Xte - mu) / sd); y = torch.tensor(ytr)
    net = torch.nn.Linear(a.shape[1], 3) if not hidden else torch.nn.Sequential(torch.nn.Linear(a.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 3))
    opt = torch.optim.Adam(net.parameters(), 1e-2, weight_decay=1e-2)
    for _ in range(EPOCHS):
        loss = torch.nn.functional.cross_entropy(net(a), y); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return torch.softmax(net(b), 1).numpy()


def auc(score, pos):
    r = score.argsort().argsort() + 1; n1 = pos.sum(); n0 = len(pos) - n1
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def report(name, P, y):
    """P (n, 3) probabilities, y (n,) -> one line."""
    off = 1 - P[:, 0]; pos = y > 0; k = int(pos.sum()); flag = np.zeros(len(y), bool); flag[np.argsort(-off)[:k]] = True
    hit = flag & pos; foot = (P[:, 1:].argmax(1) + 1 == y) & hit
    return (f"{name}: {len(y)} rows, {k} with a foot taken off; AUC {auc(off, pos):.3f}; flagging the top {k} rows: "
            f"caught {hit.sum()} ({hit.sum() / k:.2f}), wrong {k - hit.sum()}; right foot named in {foot.sum()} of the {hit.sum()} caught")


if __name__ == "__main__":
    import os
    POSE = os.environ.get("POSE") == "1"; D = knn.load(); d = np.load("moves.npz")
    HOLDS = os.environ.get("HOLDS", ""); Hl = {"touched": D["holds"], "route": D["route"]}.get(HOLDS)
    ONLY = os.environ.get("ROWS", "")                       # ROWS=route: same rows as HOLDS=route, without hold features
    idx, X, y = table(D, d["A"][knn.ok_rows(d)] if POSE else None, Hl)
    if ONLY == "route":
        keep = np.array([D["route"][i] is not None and len(D["route"][i]) > 0 for i in idx]); idx, X, y = idx[keep], X[keep], y[keep]
    fold = np.array([zlib.crc32(v.encode()) % FOLDS for v in D["vid"][idx]])
    te = D["test"][idx]; tr = D["train"][idx]
    out = [f"features {X.shape[1]} ({'with' if POSE else 'without'} pose joints; holds: {HOLDS or 'none'}; rows: {ONLY or 'all'})",f"single-hand landing moves {len(y)}: no foot taken off {(y == 0).sum()}, foot opposite the hand {(y == 1).sum()}, foot on the hand's side {(y == 2).sum()}", ""]
    for name, hidden in (("softmax regression", 0), ("MLP 32", 32)):
        cv = np.zeros((len(y), 3)); tv = np.zeros((te.sum(), 3))
        for s in range(SEEDS):
            for f in range(FOLDS): cv[fold == f] += fit_predict(X[fold != f], y[fold != f], X[fold == f], hidden, s) / SEEDS
            tv += fit_predict(X[tr], y[tr], X[te], hidden, s) / SEEDS
        out += [report(f"{name}, 5-fold over videos", cv, y), report(f"{name}, test v2", tv, y[te])]
    base = np.tile([(y == c).mean() for c in range(3)], (len(y), 1))
    out += ["", f"chance: flagging {(y > 0).sum()} rows at random catches {(y > 0).mean():.2f} of them",
            "transformer, test v2 (flag_stats / memory): caught 3 of 32 with 72 wrong (all air candidates attached); 0 of 32 with 2 wrong (attach top)"]
    txt = "\n".join(out); print(txt); open("foot_off" + "_pose" * POSE + f"_{HOLDS}" * bool(HOLDS) + "_compact" * (COMPACT and bool(HOLDS)) + f"_rows{ONLY}" * bool(ONLY) + ".txt", "w", encoding="utf-8").write(txt + "\n")
