"""Small transformer for the next move vs the kNN hold-density baseline, with a learning curve.

Question (11/09): would a data-hungry model gain from more labels where kNN is flat? Measure before labeling more.

Data: knn.load() rows (ok_label). Inputs per row: A limb ends (lh rh lf rf, COM-of-A frame, arm units), A contacts,
and the attempt's touched hold points (same "optimistic" holds the kNN hold-density baseline uses).
Model: transformer encoder over K learned hypothesis tokens + 4 limb tokens + hold tokens. Each hypothesis outputs a
moved-limb set, a displacement per limb, an arrival contact per limb and a confidence. Training is multiple-choice
(winner-takes-all over hypotheses, confidence learns to point at the winner), so the K hypotheses become K ranked
candidates and multi-limb / wall / air moves are possible (kNN candidate lists never contain some of these).
Augmentation: left/right mirror, rotation +-10 deg, scale 0.9-1.1, 10% hold dropout.
Candidates are snapped to the touched holds and de-duplicated exactly like knn.score, hit = knn.HIT rule.

Evaluation (SPLIT=v2, default since 11/09): the frozen test v2 (knn.load: top attempts, whole problems held out), trained
on D["train"] videos subsampled to 25/50/75/100 %, REPEATS runs (different subset + init) averaged.
SPLIT=cv: the 11/09 morning 5-fold cross-validation grouped by video over all rows.
kNN hold-density always gets the same video subset as its neighbour bank.

Usage (run dir, torch venv, R = <repo>): [HOLDS=touched|route] [STEPS=4000] python $R/src/tf_curve.py [quick]   -> tf_curve_<HOLDS>.txt
HOLDS=route keeps only videos whose problem holds were clicked (holds_route.json) and uses all of them as hold tokens.
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F
import knn

QUICK = "quick" in sys.argv
K, DIM, LAYERS, HMAX = int(os.environ.get("K", 40)), 64, 3, 48   # 11/13 (470): 40 hypotheses, chosen on the validation folds (461: the
                                                                  # list fills up, recall@10 +0.06, @1 and @3 the same); K=20 = up to 11/13
STEPS, BATCH = int(os.environ.get("STEPS", 600 if QUICK else 4000)), 64
FRACS = (1.0,) if QUICK else tuple(float(x) for x in os.environ.get("FRACS", "0.25,0.5,0.75,1.0").split(","))
FOLDS = 5
SPLIT = os.environ.get("SPLIT", "v2")
REPEATS = int(os.environ.get("REPEATS", 3))
HOLDS = os.environ.get("HOLDS", "touched")   # touched = holds this attempt touched (optimistic); route = all clicked problem holds
SWAP = [1, 0, 3, 2]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def tensors(D, idx):
    """Pad hold points (nearest HMAX to the limb centre) and stack one batch worth of rows."""
    n = len(idx); H = np.zeros((n, HMAX, 2), np.float32); M = np.ones((n, HMAX), bool)
    for r, i in enumerate(idx):
        h = D["holds"][i]
        if len(h):
            h = h[np.argsort(np.linalg.norm(h - D["ea"][i].mean(0), axis=1))[:HMAX]]
            H[r, :len(h)] = h; M[r, :len(h)] = False
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    return dict(ea=t(D["ea"][idx]), eb=t(D["eb"][idx]), ca=t(D["ca"][idx], torch.long), cb=t(D["cb"][idx], torch.long),
                mv=t(D["mv"][idx]), H=t(H), M=t(M, torch.bool))


def augment(b):
    n = b["ea"].shape[0]
    flip = torch.rand(n, device=dev) < 0.5
    for k in ("ea", "eb", "ca", "cb", "mv"):
        b[k] = torch.where(flip.view(-1, *[1] * (b[k].dim() - 1)), b[k][:, SWAP], b[k])
    sx = torch.where(flip, -1.0, 1.0)
    th = (torch.rand(n, device=dev) - 0.5) * np.deg2rad(20); sc = 0.9 + 0.2 * torch.rand(n, device=dev)
    R = torch.stack([torch.stack([torch.cos(th), -torch.sin(th)], -1), torch.stack([torch.sin(th), torch.cos(th)], -1)], -2)
    R = R * sc.view(-1, 1, 1) * torch.stack([sx, torch.ones_like(sx)], -1).view(-1, 1, 2)   # mirror x, then rotate+scale
    for k in ("ea", "eb", "H"):
        b[k] = b[k] @ R.transpose(1, 2)
    b["M"] = b["M"] | (torch.rand(b["M"].shape, device=dev) < 0.1)
    return b


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.limb_in = nn.Linear(2 + 4, DIM); s.limb_id = nn.Parameter(torch.randn(4, DIM) * 0.02)
        s.hold_in = nn.Linear(2, DIM); s.hold_tag = nn.Parameter(torch.randn(DIM) * 0.02)
        s.hyp = nn.Parameter(torch.randn(K, DIM) * 0.02)
        layer = nn.TransformerEncoderLayer(DIM, 4, 4 * DIM, dropout=0.1, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        s.head = nn.Linear(DIM, 4 + 8 + 12 + 1)

    def forward(s, b):
        n = b["ea"].shape[0]; c = b["ea"].mean(1, keepdim=True)            # centre on the limbs (as knn.key)
        limb = s.limb_in(torch.cat([b["ea"] - c, F.one_hot(b["ca"].clamp(0, 3), 4).float()], -1)) + s.limb_id
        hold = s.hold_in(b["H"] - c) + s.hold_tag
        x = torch.cat([s.hyp.expand(n, -1, -1), limb, hold], 1)
        pad = torch.cat([torch.zeros(n, K + 4, dtype=torch.bool, device=dev), b["M"]], 1)
        o = s.head(s.enc(x, src_key_padding_mask=pad)[:, :K])
        return o[..., :4], o[..., 4:12].view(n, K, 4, 2), o[..., 12:24].view(n, K, 4, 3), o[..., 24]


def hyp_loss(out, b):
    mvl, off, ctl, conf = out
    mv = b["mv"][:, None].expand_as(mvl)
    l_mv = F.binary_cross_entropy_with_logits(mvl, mv, reduction="none").sum(-1)
    d = (b["eb"] - b["ea"])[:, None]
    l_off = (F.smooth_l1_loss(off, d.expand_as(off), reduction="none", beta=0.1).sum(-1) * mv).sum(-1)
    cb = b["cb"].clamp(0, 2)[:, None].expand(-1, K, -1)
    use = mv * (b["cb"] < 3)[:, None].float()
    l_ct = (F.cross_entropy(ctl.reshape(-1, 3), cb.reshape(-1), reduction="none").view_as(use) * use).sum(-1)
    L = l_mv + 4 * l_off + 0.5 * l_ct                                       # (n, K)
    w = L.argmin(1)
    return L.gather(1, w[:, None]).mean() + 0.05 * L.mean() + F.cross_entropy(conf, w)


def train(D, idx, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = np.array([i for i in idx if D["mv"][i].any()])
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS, pct_start=0.1)
    full = tensors(D, idx)
    for _ in range(STEPS):
        sel = torch.as_tensor(rng.integers(0, len(idx), BATCH), device=dev)
        b = augment({k: v[sel] for k, v in full.items()})
        loss = hyp_loss(net(b), b); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def tf_cands(net, D, q, dedupe=None):
    """dedupe(cands, k, row) replaces knn.dedupe (dedupe_test.py: merge by hold instead of by 0.15 arm)."""
    b = tensors(D, q); mvl, off, ctl, conf = net(b)
    order = conf.argsort(1, descending=True).cpu().numpy()
    mvp, offn, ctn = (mvl > 0).cpu().numpy(), off.cpu().numpy(), ctl.argmax(-1).cpu().numpy()
    mvarg = mvl.argmax(-1).cpu().numpy(); out = []
    for r, i in enumerate(q):
        cands = []
        for k in order[r]:
            mv = mvp[r, k].copy()
            if not mv.any(): mv[mvarg[r, k]] = True
            cands.append((mv, D["ea"][i] + offn[r, k], ctn[r, k]))
        cands = knn.snap(cands, D["holds"][i]) if len(D["holds"][i]) else cands
        reg = None if os.environ.get("DEDUPE") == "point" else D["regions"][i]    # 11/12: one candidate a hold; DEDUPE=point = the rule up to 11/11
        out.append(knn.back_last(dedupe(cands, max(knn.KS), i) if dedupe else knn.dedupe(cands, max(knn.KS), reg), D["back"][i]))
    return out


def knn_density(B, D, i):
    if not len(D["holds"][i]):                                              # no hold points: plain kNN
        return knn.dedupe(knn.knn_cands(B, D["ea"][i], D["ca"][i]), max(knn.KS))
    return knn.dedupe(knn.kde_cands(B, D["ea"][i], D["ca"][i], D["holds"][i]), max(knn.KS))


def rank(D, i, cands, hold=False):
    """hold=True (11/12): a target on the same hold region as the clicked point is right too (knn.same_spot); looser than
    the point rule (within knn.HIT of the click), so say which rule a number comes from."""
    reg = D["regions"][i] if hold else None
    for n, (mv, tgt, ct) in enumerate(cands):
        if (mv == D["mv"][i]).all() and all(knn.same_spot(tgt[l], D["eb"][i][l], reg) for l in np.where(mv)[0]):
            return n
    return np.inf


def rank_split(D, i, cands, hold=False):
    """Multi-limb label rows are mostly sequential single-limb moves merged into one row (11/09): any one of the
    moving limbs reaching its labeled target is a valid next step. Single-limb rows score exactly as rank().
    hold=True: the hold rule of rank()."""
    true = np.where(D["mv"][i])[0]; reg = D["regions"][i] if hold else None
    for n, (mv, tgt, ct) in enumerate(cands):
        if (mv == D["mv"][i]).all() and all(knn.same_spot(tgt[l], D["eb"][i][l], reg) for l in true):
            return n
        if mv.sum() == 1 and len(true) > 1:
            l = int(np.where(mv)[0][0])
            if l in true and knn.same_spot(tgt[l], D["eb"][i][l], reg): return n
    return np.inf


def kind(D, i):
    m = D["mv"][i]
    if m.sum() > 1: return "multi-limb"
    if m.sum() == 0: return "no move"
    return {0: "single -> hold", 1: "single -> wall", 2: "single -> air"}.get(int(D["cb"][i][m][0]), "single -> ?")


def main():
    t0 = time.time(); D = knn.load(); rng = np.random.default_rng(0)
    if HOLDS == "route":                                    # every hold of the problem (clicked), not only touched ones
        keep = np.array([r is not None for r in D["route"]])
        D = {k: (v[keep] if isinstance(v, np.ndarray) else [x for x, m in zip(v, keep) if m]) for k, v in D.items()}
        D["holds"] = D["route"]
    vids = np.unique(D["vid"]); rng.shuffle(vids); fold_of = {v: f % FOLDS for f, v in enumerate(vids)}
    fold = np.array([fold_of[v] for v in D["vid"]])
    res = {(m, fr): {} for m in ("transformer", "kNN hold-density", "transformer split", "kNN hold-density split") for fr in FRACS}
    for f in (range(1) if QUICK else range(FOLDS if SPLIT == "cv" else REPEATS)):
        if SPLIT == "cv":
            te = np.where(fold == f)[0]; trv = np.array([v for v in vids if fold_of[v] != f])
        else:                                               # fixed test v2, train only on videos outside its problems
            te = np.where(D["test"])[0]; trv = np.unique(D["vid"][D["train"]])
        for fr in FRACS:
            keep = np.random.default_rng(100 + f).permutation(trv)[:max(1, int(round(fr * len(trv))))]
            tr = np.where(np.isin(D["vid"], keep))[0]
            net = train(D, tr, seed=f)
            for i, c in zip(te, tf_cands(net, D, te)):
                res[("transformer", fr)][(f, i)] = rank(D, i, c); res[("transformer split", fr)][(f, i)] = rank_split(D, i, c)
            B = knn.bank(D, tr)
            for i in te:
                c = knn_density(B, D, i)
                res[("kNN hold-density", fr)][(f, i)] = rank(D, i, c); res[("kNN hold-density split", fr)][(f, i)] = rank_split(D, i, c)
            print(f"fold {f} frac {fr:.2f}: {len(keep)} train videos, {len(tr)} rows, test {len(te)} rows, {time.time() - t0:.0f}s", flush=True)
    rows = sorted(res[("transformer", FRACS[-1])])
    kinds = np.array([kind(D, i) for _, i in rows])
    how = "quick: 1 run" if QUICK else (f"{FOLDS}-fold CV by video" if SPLIT == "cv" else f"test v2, mean of {REPEATS} runs")
    ntr = len(trv) if SPLIT != "cv" else len(vids) * (FOLDS - 1) / FOLDS
    out = [f"{len(set(i for _, i in rows))} test rows ({how}), {len(vids)} videos, device {dev}, "
           f"{STEPS} steps, K={K} hypotheses, hit = same limb set + every target within {knn.HIT} arm, holds = {HOLDS}", ""]
    for fr in FRACS:
        n_v = int(round(fr * ntr))
        for m in ("kNN hold-density", "transformer"):
            r = np.array([res[(m, fr)][i] for i in rows])
            out.append(f"frac {fr:.2f} (~{n_v} train videos) {m:17s} hit@1 {(r < 1).mean():.3f}  hit@3 {(r < 3).mean():.3f}  hit@5 {(r < 5).mean():.3f}  hit@10 {(r < 10).mean():.3f}")
    out += ["", "by move kind at frac 1.00 (hit@3 and hit@10: kNN / transformer)"]
    for k in ("single -> hold", "single -> wall", "single -> air", "multi-limb"):
        s = kinds == k
        if not s.any(): continue
        a = np.array([res[("kNN hold-density", FRACS[-1])][rows[j]] for j in np.where(s)[0]])
        b = np.array([res[("transformer", FRACS[-1])][rows[j]] for j in np.where(s)[0]])
        out.append(f"  {k:15s} {s.sum() // len({f for f, _ in rows}):4d} rows  @3 {(a < 3).mean():.3f} / {(b < 3).mean():.3f}   @10 {(a < 10).mean():.3f} / {(b < 10).mean():.3f}")
    out += ["", "multi-limb rows at frac 1.00: strict (every moving limb right) vs split (any one moving limb right = valid next step)"]
    nl = np.array([D["mv"][i].sum() for _, i in rows])
    for lab, s in (("2 limbs", nl == 2), ("3+ limbs", nl >= 3), ("all multi", nl >= 2), ("ALL ROWS", nl >= 0)):
        for m in ("kNN hold-density", "transformer"):
            for sc in ("", " split"):
                r = np.array([res[(m + sc, FRACS[-1])][rows[j]] for j in np.where(s)[0]])
                out.append(f"  {lab:9s} {s.sum() // len({f for f, _ in rows}):4d} rows  {m + (' split' if sc else ' strict'):24s} "
                           + "  ".join(f"@{k} {(r < k).mean():.3f}" for k in (1, 3, 5, 10)))
    out.append(f"\n{time.time() - t0:.0f}s total")
    txt = "\n".join(out); print(txt)
    open(f"tf_curve_{HOLDS}{'_v2' if SPLIT != 'cv' else ''}{'_quick' if QUICK else ''}.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
