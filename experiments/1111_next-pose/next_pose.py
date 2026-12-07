"""Next stance as a whole body: the 25 joints of the arrival stance B, from stance A and the move (11/11).

Why: the candidate model only says "which limb goes where". A recommendation should be a stance, and the physics sim
wants a 2D joint hint for the next stance too (the hand-off format has none for it).
Input per row: joints of A (xy + seen flag), limb ends and contacts at A, limb ends and contacts at B (an air limb's
end is not given), which limbs move. Output: joints of B (xy), predicted as A + offset.
Rows: ok_body only (the pose agrees with the clicks at A and B). Train = D["train"], early stop on the table's own
"val" videos, test = test v2 (D["test"]). Left/right mirror doubles the training rows.
Compared: copy A (the body does not move), kNN (mean offset of the 8 nearest training moves), MLP (3 seeds).
Error = distance (arm lengths) on joints seen in both A and B.

Input (in run/): moves.npz / moves.csv (dataprep/build_table.py) and the split files of data/splits (knn.load).
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src python $R/experiments/1111_next-pose/next_pose.py
  -> run/next_pose.txt, run/next_pose_pred.npz (test rows: A, B, MLP prediction; draw with next_pose_draw.py),
     run/next_pose_mlp.pt (weights of the 3 seeds; predict() below reads it)
ponytail: one plain MLP giving one pose per move (the mean of what people do); a sampler if several distinct body
positions per move turn out to matter.
"""
import csv, os, pathlib, numpy as np, torch, knn

FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19, 24, 23]   # left <-> right joints
GROUPS = dict(hips=[11, 12], shoulders=[5, 6], elbows=[7, 8], knees=[13, 14], body=list(range(5, 17)))
SEEN, K, SEEDS, EPOCHS = 0.3, 8, 3, 600
SHIFT = float(os.environ.get("SHIFT", 0))               # 0: offsets are learned on top of A (default; 0.211 body error); 1: on top of A + limb-end shift (0.220, no gain)
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def feats(A, ea, ca, eb, cb, mv):
    n = len(A); va = A[..., 2:] > SEEN; ebz = np.where((cb == 2)[..., None], 0, np.nan_to_num(eb))
    key = np.concatenate([np.nan_to_num(ea).reshape(n, -1), ebz.reshape(n, -1), np.eye(4)[ca].reshape(n, -1), np.eye(4)[cb].reshape(n, -1), mv], 1)
    return np.concatenate([(A[..., :2] * va).reshape(n, -1), va.reshape(n, -1), key], 1).astype(np.float32), key.astype(np.float32)


def base_pose(A, ea, ca, eb, cb, shift=None):
    """A moved by the mean shift of the limb ends that touch something in A and in B (0 for unseen A joints)."""
    w = ((ca != 2) & (cb != 2))[..., None]; sh = (np.nan_to_num(eb - ea) * w).sum(1) / np.maximum(w.sum(1), 1)
    return (A[..., :2] + (SHIFT if shift is None else shift) * sh[:, None]) * (A[..., 2:] > SEEN)


def target(A, B, ea, ca, eb, cb, mv=None):
    """Offset from the base pose (the net gives the absolute place of unseen A joints) and the mask of seen B joints."""
    return (B[..., :2] - base_pose(A, ea, ca, eb, cb)).reshape(len(A), -1).astype(np.float32), np.repeat(B[..., 2] > SEEN, 2, 1).astype(np.float32)


def mirror(A, B, ea, ca, eb, cb, mv):
    fx = lambda J: np.concatenate([-J[:, FLIP, :1], J[:, FLIP, 1:]], 2); fe = lambda e: np.concatenate([-e[:, knn.SWAP, :1], e[:, knn.SWAP, 1:]], 2)
    return fx(A), fx(B), fe(ea), ca[:, knn.SWAP], fe(eb), cb[:, knn.SWAP], mv[:, knn.SWAP]


def make_net(n_in=127):
    nn = torch.nn
    return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 50))


def predict(A, ea, ca, eb, cb, mv, path="next_pose_mlp.pt"):
    """Joints of B (n, 25, 2) for any moves, e.g. candidates (cand_pose.py): mean of the seeds saved by this script's main.
    A (n, 25, 3), ea / eb (n, 4, 2), ca / cb (n, 4) int, mv (n, 4) bool. Rows are in A's frame (COM of A, arm units)."""
    X, _ = feats(A, ea, ca, eb, cb, np.asarray(mv, np.float32)); out = []
    for sd in torch.load(path):
        net = make_net(X.shape[1]); net.load_state_dict(sd); net.eval()
        with torch.no_grad(): out.append(net(torch.tensor(X)).numpy())
    return base_pose(A, ea, ca, eb, cb) + np.mean(out, 0).reshape(-1, 25, 2)


def fit(Xtr, Ytr, Mtr, Xva, Yva, Mva, seed):
    torch.manual_seed(seed); nn = torch.nn
    net = make_net(Xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); T = torch.tensor
    loss = lambda X, Y, M: (nn.functional.huber_loss(net(T(X)), T(Y), reduction="none", delta=0.5) * T(M)).sum() / T(M).sum()
    best = (np.inf, None, 0)
    for ep in range(EPOCHS):
        net.train(); opt.zero_grad(); loss(Xtr, Ytr, Mtr).backward(); opt.step()
        if ep % 10 == 9:
            net.eval()
            with torch.no_grad(): v = float(loss(Xva, Yva, Mva))
            if v < best[0]: best = (v, {k: x.clone() for k, x in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1]); net.eval()
    return net, best[2]


if __name__ == "__main__":
    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d); D = knn.load()
    A, B, split = d["A"][ok], d["B"][ok], d["split"][ok]
    args = lambda idx: (A[idx], B[idx], D["ea"][idx], D["ca"][idx], D["eb"][idx], D["cb"][idx], D["mv"][idx].astype(np.float32))
    body = D["body"]; te = np.where(D["test"] & body)[0]; tr = np.where(D["train"] & body & (split != "val"))[0]; va = np.where(D["train"] & body & (split == "val"))[0]
    P(f"rows with a trusted body pose: train {len(tr)}, val {len(va)}, test v2 {len(te)} (of {int(D['test'].sum())} test rows); videos train {len(set(D['vid'][tr]))}, test {len(set(D['vid'][te]))}")
    a = args(tr); am = mirror(*a); tr2 = [np.concatenate([x, y]) for x, y in zip(a, am)]
    Xtr, Ktr = feats(tr2[0], *tr2[2:]); Ytr, Mtr = target(*tr2)
    Xva, _ = feats(args(va)[0], *args(va)[2:]); Yva, Mva = target(*args(va))
    Xte, Kte = feats(args(te)[0], *args(te)[2:]); Yte, _ = target(*args(te))
    At, Bt = A[te], B[te]; vA = At[..., 2] > SEEN; both = vA & (Bt[..., 2] > SEEN)
    base = base_pose(*args(te)[:1], *args(te)[2:6])                      # what the offsets are added to
    # kNN: mean offset of the K nearest training moves (same key as the net sees, standardised)
    mu, sd = Ktr.mean(0), Ktr.std(0) + 1e-6; dist = np.linalg.norm(((Kte - mu) / sd)[:, None] - ((Ktr - mu) / sd)[None], axis=2)
    nb = np.argsort(dist, 1)[:, :K]; Yk = (Ytr[nb] * Mtr[nb]).sum(1) / np.maximum(Mtr[nb].sum(1), 1e-6)
    preds = {"copy A (body stays)": At[..., :2], "A + mean limb-end shift": base_pose(*args(te)[:1], *args(te)[2:6], shift=1), f"kNN, {K} nearest moves": base + Yk.reshape(-1, 25, 2)}
    mlp, eps, nets = [], [], []
    for s in range(SEEDS):
        net, ep = fit(Xtr, Ytr, Mtr, Xva, Yva, Mva, s); eps.append(ep); nets.append(net.state_dict())
        with torch.no_grad(): mlp.append(base + net(torch.tensor(Xte)).numpy().reshape(-1, 25, 2))
    if not SHIFT: torch.save(nets, "next_pose_mlp.pt")                      # for predict(); it assumes the default base (A)
    preds[f"MLP (mean of {SEEDS} seeds)"] = np.mean(mlp, 0)
    P(f"MLP input {Xtr.shape[1]} numbers, training rows with mirror {len(Xtr)}, best epoch per seed {eps}")
    err = lambda p: np.where(both, np.linalg.norm(p - Bt[..., :2], axis=2), np.nan)       # (rows, 25), NaN where unseen
    mv = D["mv"][te]; kind = np.where(mv.sum(1) > 1, "multi-limb", np.where(mv[:, :2].any(1), "one hand", "one foot"))
    P(f"\ntest v2, mean joint error in arm lengths (x47 = about cm for a 170 cm climber); joints seen in both A and B")
    P(f"{'':28s}" + "".join(f"{g:>11s}" for g in GROUPS) + "   body, median row")
    for name, p in preds.items():
        e = err(p); P(f"{name:28s}" + "".join(f"{np.nanmean(e[:, j]):11.3f}" for j in GROUPS.values()) + f"   {np.nanmedian(np.nanmean(e[:, GROUPS['body']], 1)):.3f}")
    for s, p in enumerate(mlp): P(f"  MLP seed {s}: body {np.nanmean(err(p)[:, GROUPS['body']]):.3f}")
    P("\nby kind of move (body joints): rows, then " + ", ".join(preds))
    for k in ("one hand", "one foot", "multi-limb"):
        P(f"  {k:10s} {int((kind == k).sum()):4d}  " + "  ".join(f"{np.nanmean(err(p)[kind == k][:, GROUPS['body']]):.3f}" for p in preds.values()))
    e0 = np.nanmean(err(preds["copy A (body stays)"])[:, GROUPS["body"]], 1); em = np.nanmean(err(preds[f"MLP (mean of {SEEDS} seeds)"])[:, GROUPS["body"]], 1)
    P("\nby how far the body really moved (copy A error of the row): rows, copy A, MLP")
    for lo, hi in ((0, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 9)):
        s = (e0 >= lo) & (e0 < hi); P(f"  {lo:.2f}-{hi:.2f} arm {int(s.sum()):4d}  {np.nanmean(e0[s]):.3f}  {np.nanmean(em[s]):.3f}")
    P(f"rows where the MLP is closer than copy A: {np.nanmean(em < e0):.2f}")
    np.savez("next_pose_pred.npz", row=D["vid"][te], A=At, B=Bt, pred=preds[f"MLP (mean of {SEEDS} seeds)"], knn=preds[f"kNN, {K} nearest moves"],
             ea=D["ea"][te], eb=D["eb"][te], cb=D["cb"][te], mv=mv, err_copy=e0, err_mlp=em)
    pathlib.Path("next_pose.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
