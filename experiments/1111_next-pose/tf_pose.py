"""Candidate transformer (tf_curve) with a pose output per hypothesis: is one model enough for move + whole body? (11/11)

Why: next_pose.py is a separate MLP that turns one move into the 25 joints of stance B (0.211 arm). The user asked to
fold it into the candidate transformer: each of the K hypothesis slots also gives the joints of B, so every candidate
comes with its own body pose (not one mean pose per move), from one model.
Changes against tf_curve.Net: 25 joint tokens of stance A as extra input (hidden for joints not seen and for rows whose
pose is not trusted), and a second head on each hypothesis token: offset of the 25 joints from A.
Pose loss: masked Huber on the winning hypothesis only (the winner is still picked by the move loss alone), rows with a
trusted body pose only. Everything else (K, steps, augmentation, snapping, scoring) is tf_curve's.

Variants, REPEATS seeds each, test v2:
  base                  = tf_curve as it is (must give the known recall)
  + joints in           = does seeing the body change the candidates?
  + joints in, pose out = the merged model
Reported: recall of the real move (tf_curve.rank_split, all test rows) and the pose error on test rows with a trusted
pose (mean over rows of the mean body-joint error, joints seen in A and B), against copy A and the MLP of next_pose.py
on the same rows (read from next_pose_pred.npz, so run next_pose.py first).
  winner slot  = the hypothesis closest to the real move; COND=1: its token + the real move (as the MLP is given)
  hit in list  = the candidate of the final top 10 that is the real move (strict: same limbs, all targets within HIT),
                 its token + the candidate's own snapped targets and contacts
First try (COND=0, token only, run/tf_pose_slot.txt): recall kept (0.746 -> 0.767 @10) but pose 0.316 against the MLP's
0.211, and the pose's limb ends sat 0.35 arm from the candidate's snapped targets: a token does not know where the
candidate ends up after snapping. So the pose head is now told the move (COND=1, default).

Input (in run/): moves.npz / moves.csv and the split files (knn.load), next_pose_pred.npz (next_pose.py in this folder).
Usage (from run/, R = <repo>, needs torch; about 10 min on a laptop GPU): [COND=0] PYTHONPATH=$R/src python $R/experiments/1111_next-pose/tf_pose.py
  -> run/tf_pose.txt, run/tf_pose_pred.npz (seed 0, winner slot; same layout as next_pose_pred.npz, draw with
     PRED=tf_pose_pred.npz next_pose_draw.py)
ponytail: trained with the real move on the winner token only; train it on every listed candidate's own move if the
pose of non-winning candidates matters and looks off.
"""
import os, pathlib, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import knn, tf_curve as T
from next_pose import FLIP, SEEN, GROUPS

END = [23, 24, 17, 20]                                  # joints that are the limb ends lh rh lf rf (build_table.END)
assert [FLIP[FLIP[j]] for j in range(25)] == list(range(25)) and [FLIP[END[l]] for l in range(4)] == [END[l] for l in T.SWAP]
K, DIM, dev = T.K, T.DIM, T.dev
WP, REPEATS = float(os.environ.get("WP", 4)), int(os.environ.get("REPEATS", 3))
COND = os.environ.get("COND", "1") == "1"               # 1: pose head = hypothesis token + the move it is the pose of; 0: token only (first try, run/tf_pose_slot.txt)
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def tensors(D, idx):
    b = T.tensors(D, idx); t = lambda a: torch.as_tensor(np.nan_to_num(a), dtype=torch.float32, device=dev)
    b["A"], b["B"] = t(D["A"][idx]), t(D["B"][idx]); b["body"] = torch.as_tensor(D["body"][idx], device=dev)
    return b


def augment(b):
    """tf_curve.augment (same random draws in the same order) + the same mirror / rotation / scale on the joints."""
    n = b["ea"].shape[0]; flip = torch.rand(n, device=dev) < 0.5
    sw = lambda k, perm: torch.where(flip.view(-1, *[1] * (b[k].dim() - 1)), b[k][:, perm], b[k])
    for k in ("ea", "eb", "ca", "cb", "mv"): b[k] = sw(k, T.SWAP)
    for k in ("A", "B"): b[k] = sw(k, FLIP)
    sx = torch.where(flip, -1.0, 1.0)
    th = (torch.rand(n, device=dev) - 0.5) * np.deg2rad(20); sc = 0.9 + 0.2 * torch.rand(n, device=dev)
    R = torch.stack([torch.stack([torch.cos(th), -torch.sin(th)], -1), torch.stack([torch.sin(th), torch.cos(th)], -1)], -2)
    R = (R * sc.view(-1, 1, 1) * torch.stack([sx, torch.ones_like(sx)], -1).view(-1, 1, 2)).transpose(1, 2)
    for k in ("ea", "eb", "H"): b[k] = b[k] @ R
    for k in ("A", "B"): b[k] = torch.cat([b[k][..., :2] @ R, b[k][..., 2:]], -1)
    b["M"] = b["M"] | (torch.rand(b["M"].shape, device=dev) < 0.1)
    return b


class Net(T.Net):
    def __init__(s, joints):
        super().__init__(); s.joints = joints                              # new layers come after tf_curve's: same init for the old ones
        s.joint_in = nn.Linear(2, DIM); s.joint_id = nn.Parameter(torch.randn(25, DIM) * 0.02)
        s.pose = nn.Sequential(nn.Linear(DIM + 28, 128), nn.ReLU(), nn.Linear(128, 50)) if COND else nn.Linear(DIM, 50)

    def forward(s, b):
        n = b["ea"].shape[0]; c = b["ea"].mean(1, keepdim=True)
        limb = s.limb_in(torch.cat([b["ea"] - c, F.one_hot(b["ca"].clamp(0, 3), 4).float()], -1)) + s.limb_id
        x = [s.hyp.expand(n, -1, -1), limb, s.hold_in(b["H"] - c) + s.hold_tag]
        pad = [torch.zeros(n, K + 4, dtype=torch.bool, device=dev), b["M"]]
        if s.joints:
            x.append(s.joint_in(b["A"][..., :2] - c) + s.joint_id); pad.append(~((b["A"][..., 2] > SEEN) & b["body"][:, None]))
        h = s.enc(torch.cat(x, 1), src_key_padding_mask=torch.cat(pad, 1))[:, :K]; o = s.head(h)
        return (o[..., :4], o[..., 4:12].view(n, K, 4, 2), o[..., 12:24].view(n, K, 4, 3), o[..., 24]), h

    def poses(s, h, b, mv, eb, cb):
        """Joints of B from one hypothesis token per row (h: (n, DIM)). COND: the head is also told which move the pose is
        for (limbs, limb ends at arrival, contacts; an air limb's end is not given, as in next_pose)."""
        if COND:
            c = b["ea"].mean(1, keepdim=True)
            h = torch.cat([h, mv, ((eb - c) * (cb != 2)[..., None]).flatten(1), F.one_hot(cb.clamp(0, 3), 4).float().flatten(1)], -1)
        return b["A"][..., :2] * (b["A"][..., 2:] > SEEN) + s.pose(h).view(-1, 25, 2)   # as next_pose: offsets on top of A, 0 for unseen joints


def move_loss(o, b):
    """tf_curve.hyp_loss up to the per-hypothesis loss (n, K)."""
    mvl, off, ctl, conf = o; mv = b["mv"][:, None].expand_as(mvl)
    l_mv = F.binary_cross_entropy_with_logits(mvl, mv, reduction="none").sum(-1)
    l_off = (F.smooth_l1_loss(off, (b["eb"] - b["ea"])[:, None].expand_as(off), reduction="none", beta=0.1).sum(-1) * mv).sum(-1)
    use = mv * (b["cb"] < 3)[:, None].float()
    l_ct = (F.cross_entropy(ctl.reshape(-1, 3), b["cb"].clamp(0, 2)[:, None].expand(-1, K, -1).reshape(-1), reduction="none").view_as(use) * use).sum(-1)
    return l_mv + 4 * l_off + 0.5 * l_ct


def loss_fn(net, b, wp):
    o, h = net(b); L = move_loss(o, b); w = L.argmin(1); loss = L.gather(1, w[:, None]).mean() + 0.05 * L.mean() + F.cross_entropy(o[3], w)
    if wp:
        m = ((b["B"][..., 2] > SEEN) & b["body"][:, None]).float()
        pose = net.poses(h[torch.arange(len(w)), w], b, b["mv"], b["eb"], b["cb"])            # winner token, real move
        e = F.huber_loss(pose, b["B"][..., :2], reduction="none", delta=0.5).sum(-1)
        loss = loss + wp * (e * m).sum() / m.sum().clamp(min=1)
    return loss


def train(D, idx, seed, joints, wp):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = np.array([i for i in idx if D["mv"][i].any()])
    net = Net(joints).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=T.STEPS, pct_start=0.1)
    full = tensors(D, idx)
    for _ in range(T.STEPS):
        sel = torch.as_tensor(rng.integers(0, len(idx), T.BATCH), device=dev)
        b = augment({k: v[sel] for k, v in full.items()})
        loss = loss_fn(net, b, wp); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def predict(net, D, q):
    """tf_curve.tf_cands, plus per row: the pose of every listed candidate and the pose of the winner slot."""
    b = tensors(D, q); o, h = net(b); mvl, off, ctl, conf = o
    win = move_loss(o, b).argmin(1); wpose = net.poses(h[torch.arange(len(q)), win], b, b["mv"], b["eb"], b["cb"]).cpu().numpy()
    order = conf.argsort(1, descending=True).cpu().numpy()
    mvp, offn, ctn, mvarg = (mvl > 0).cpu().numpy(), off.cpu().numpy(), ctl.argmax(-1).cpu().numpy(), mvl.argmax(-1).cpu().numpy()
    res, rows, slots, mvs, ebs, cbs = [], [], [], [], [], []
    for r, i in enumerate(q):
        cs, slot = [], {}
        for k in order[r]:
            mv = mvp[r, k].copy()
            if not mv.any(): mv[mvarg[r, k]] = True
            cs.append((mv, D["ea"][i] + offn[r, k], ctn[r, k])); slot[id(mv)] = k      # snap / dedupe keep the mv array object
        cs = knn.back_last(knn.dedupe(knn.snap(cs, D["holds"][i]) if len(D["holds"][i]) else cs, max(knn.KS)), D["back"][i])
        res.append(cs)
        for mv, tgt, ct in cs:                                              # the candidate as the pose head is told it: after snapping
            rows.append(r); slots.append(slot[id(mv)]); mvs.append(mv); ebs.append(np.where(mv[:, None], tgt, D["ea"][i])); cbs.append(np.where(mv, ct, D["ca"][i]))
    t = lambda a, dt: torch.as_tensor(np.array(a), dtype=dt, device=dev); rows = t(rows, torch.long)
    pose = net.poses(h[rows, t(slots, torch.long)], {k: v[rows] for k, v in b.items()}, t(mvs, torch.float32), t(ebs, torch.float32), t(cbs, torch.long)).cpu().numpy()
    return list(zip(res, np.split(pose, np.cumsum([len(c) for c in res])[:-1]))), wpose


if __name__ == "__main__":
    t0 = time.time(); d = np.load(os.environ.get("MOVES", "moves") + ".npz"); ok = knn.ok_rows(d); D = knn.load()
    D["A"], D["B"] = d["A"][ok], d["B"][ok]
    tr, te = np.where(D["train"])[0], np.where(D["test"])[0]; tb = np.where(D["body"][te])[0]; teb = te[tb]     # tb: places in te
    ref = np.load("next_pose_pred.npz"); assert len(ref["err_mlp"]) == len(teb) and (ref["row"] == D["vid"][teb]).all(), "next_pose_pred.npz is from another table"
    At, Bt = D["A"][teb], D["B"][teb]; both = (At[..., 2] > SEEN) & (Bt[..., 2] > SEEN); body = GROUPS["body"]
    err = lambda p, r: np.nanmean(np.where(both[r], np.linalg.norm(p - Bt[r][:, :2], axis=1), np.nan)[body])     # one row, body joints
    P(f"train rows {len(tr)} ({int(D['body'][tr].sum())} with a trusted pose), test v2 rows {len(te)} ({len(teb)} with a trusted pose), "
      f"{T.STEPS} steps, K={K}, pose weight {WP}, pose head {'told the move' if COND else 'token only'}, {REPEATS} seeds, device {dev}")
    P(f"reference on the {len(teb)} test rows (row means): copy A {np.nanmean(ref['err_copy']):.3f}, MLP of next_pose.py given the real move {np.nanmean(ref['err_mlp']):.3f}\n")
    for name, joints, wp in (("base (tf_curve)", False, 0), ("+ joints in", True, 0), ("+ joints in, pose out", True, WP)):
        rk, ew, eh, nh, em, ec, gap = [], [], [], [], [], [], []
        for s in range(REPEATS):
            res, wpose = predict(train(D, tr, s, joints, wp), D, te)
            rk.append([T.rank_split(D, i, c) for i, (c, _) in zip(te, res)])
            if not wp: continue
            ew.append(np.nanmean([err(wpose[tb[r]], r) for r in range(len(teb))]))
            hit = [(r, T.rank(D, teb[r], res[tb[r]][0])) for r in range(len(teb))]; hit = [(r, int(n)) for r, n in hit if n < np.inf]
            eh.append(np.nanmean([err(res[tb[r]][1][n], r) for r, n in hit])); nh.append(len(hit))
            em.append(ref["err_mlp"][[r for r, _ in hit]].mean()); ec.append(ref["err_copy"][[r for r, _ in hit]].mean())
            gap.append(np.mean([np.linalg.norm(res[tb[r]][1][n][END][l] - res[tb[r]][0][n][1][l]) for r, n in hit for l in np.where(D["mv"][teb[r]])[0]]))
            if s == 0:
                np.savez("tf_pose_pred.npz", row=D["vid"][teb], A=At, B=Bt, pred=wpose[tb], ea=D["ea"][teb], eb=D["eb"][teb], cb=D["cb"][teb], mv=D["mv"][teb],
                         err_copy=ref["err_copy"], err_mlp=np.array([err(wpose[tb[r]], r) for r in range(len(teb))]))
        rk = np.array(rk)
        P(f"{name:24s} recall (split) " + "  ".join(f"@{k} {(rk < k).mean():.3f}" for k in (1, 3, 5, 10)) + "   per seed @10 " + " ".join(f"{(r < 10).mean():.3f}" for r in rk)
          + f"   [{time.time() - t0:.0f}s]")
        if wp:
            P(f"  pose, winner slot, all {len(teb)} rows: {np.mean(ew):.3f} (per seed " + " ".join(f"{x:.3f}" for x in ew) + ")")
            P(f"  pose, hit in the top 10 (strict): rows per seed {nh}; transformer {np.mean(eh):.3f}, MLP given the real move {np.mean(em):.3f}, copy A {np.mean(ec):.3f} (same rows)")
            P(f"  moved limb end of the pose vs the candidate's target (after snapping), hit rows: {np.mean(gap):.3f} arm")
    pathlib.Path("tf_pose.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
