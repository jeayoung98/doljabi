"""Routes with feet: hand plan plus foot adjustments (A) against one search over all four limbs (B).

A state is the hold of each hand and each foot; a foot may be FREE (no hold: smearing or in the air). Hands move only
to route-colour holds (route_plan.route_holds), feet to any hold. Plans end when a hand reaches the top hold.
  hands : route_plan's hand plan alone (nextmove_goal hand model, dp-model@norm), no feet: the reference
  A-rule: that hand plan; before each hand move each foot keeps its hold if it is still usable, else goes to the
          highest hold below the hip proxy (hand midpoint - HIP_DROP) within LEG of it on its side, FREE if none
  A-model: that hand plan; before each hand move each foot takes the most likely hold (or FREE) under the foot model
          p(foot hold | hands, the hand's target, the feet at the previous hand move), trained on hand-move releases
          (previous = the last hand move of the video within PREV_MS, else the earliest sample of this move)
  B     : beam search (width --beam) over four-limb states with the four-limb step model p(limb, hold | state)
          (listwise MLP over every (limb, candidate) pair, stance geometry only), the plan with the lowest cost per
          move among those reaching the top, as dp-model@norm (--b-cost, --foot-bonus: b_score). Hand moves keep
          route_plan's reach and no-down limits;
          foot moves stay within the training feet's 95th percentile distances from their hold and the hands
          (--foot-band also their height band below the hands; --flat-penalty charges hand moves that do not climb).
  AB    : A's hand moves in A's order; before each, up to MAX_FEET foot moves, all scored with B's model and searched
          with the same beam and per-move normalisation (B's feet without B's hands).
Step check (--step-only): B's joint top-k of the true (limb, hold) on held-out samples (every before-release move with
both hands on holds and both feet known), and the foot model's top-1 next to "keep the foot where it is" and A-rule.
Route check (135-ish videos, --segments always): hand and foot recall / precision against the holds a hand / foot
stays on inside the labelled segments (start and top left out), the number of foot moves between consecutive hand
moves next to the observed one, and the normalised edit distance between the planned and the observed move sequence
((limb, hold) tokens, and limbs only).
"""
import argparse
import heapq
import json
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

from climbexp.config import ROOT, load_config
from climbexp.contacts import NONE, UNKNOWN
from nextmove_baselines import N_FOLDS, folds_by_group
from nextmove_goal import TOP_MIN_FRAMES, cielab, features, hand_samples, read_labels, same_colour, stance_features
from nextmove_holdmodel import HP, fit, pack, scores_of
from route_plan import DOWN_TOL, LEN_ALPHA, layered, route_holds, volumes_of

LIMBS = ["LH", "RH", "LF", "RF"]
FREE = -1
HIP_DROP, LEG, N_MAX, PREV_MS = 0.55, 0.6, 40, 10000  # statures, statures, moves, ms
TOPK, NEAR = (1, 3, 5, 10), 0.6  # NEAR: statures, 'reachable' pairs for the hard-negative AUC
FOOT_BAND_Q, FLAT_GAIN, MAX_FEET = (0.05, 0.95), 0.05, 3  # foot height quantiles below the hands; statures; AB foot moves per hand move


class Wall:
    """Hold arrays of one video: positions (y up), sizes, confidence, CIELab colour, same-colour matrix."""
    def __init__(self, hv: dict, col: dict):
        self.ids = list(hv)
        self.index = {h: i for i, h in enumerate(self.ids)}
        self.xy = np.array([[hv[h][0], -hv[h][1]] for h in self.ids])
        self.wh = np.array([hv[h][2:4] for h in self.ids])
        self.conf = np.array([hv[h][4] for h in self.ids])
        self.known = np.array([h in col for h in self.ids])
        self.lab = np.array([cielab(col[h]) if h in col else (0.0, 0.0, 0.0) for h in self.ids])
        self.col = col
        self._same = None

    @property
    def same(self) -> np.ndarray:
        """(m, m) same_colour of every pair, 0 where a colour is unknown; built on first use."""
        if self._same is None:
            m = len(self.ids)
            self._same = np.zeros((m, m))
            for i in np.where(self.known)[0]:
                for j in np.where(self.known)[0]:
                    if j >= i:
                        self._same[i, j] = self._same[j, i] = same_colour(self.col[self.ids[i]], self.col[self.ids[j]])
        return self._same

    def pos(self, s) -> np.ndarray:
        """(4, 2) limb positions of a state; a FREE foot sits below the hands' midpoint by 2 * HIP_DROP."""
        p = np.array([self.xy[i] if i != FREE else (np.nan, np.nan) for i in s])
        hip = p[:2].mean(0) - (0, HIP_DROP)
        return np.where(np.isnan(p), hip - (0, HIP_DROP), p)

    def b_rows(self, s) -> np.ndarray:
        """(4, m, 25) four-limb step features of state s: limb one-hot, offset / distance from the moving limb, own
        FREE flag, offsets from the 3 other limbs with FREE flags, size, confidence, colour against the two hands."""
        m, p = len(self.ids), self.pos(s)
        out = np.zeros((4, m, 25), np.float32)
        hands = [s[0], s[1]]
        cdist = np.stack([np.linalg.norm(self.lab - self.lab[h], axis=1) / 100 for h in hands], 1)
        same = self.same[:, hands]
        for l in range(4):
            d = self.xy - p[l]
            others = [j for j in range(4) if j != l]
            o = np.concatenate([np.c_[(self.xy - p[j]) * (s[j] != FREE), np.full(m, float(s[j] == FREE))] for j in others], 1)
            out[l] = np.c_[np.tile(np.eye(4)[l], (m, 1)), d, np.linalg.norm(d, axis=1), np.full(m, float(s[l] == FREE)), o,
                           self.wh, self.conf, cdist, same, self.known]
        return out

    def foot_rows(self, hands, target: int, prev) -> np.ndarray:
        """(2, m + 1, 19) foot features for each foot: candidates are every hold and FREE (last row)."""
        m = len(self.ids)
        A, B, K = self.xy[hands[0]], self.xy[hands[1]], self.xy[target]
        out = np.zeros((2, m + 1, 19), np.float32)
        for f in range(2):
            own, other = prev[f], prev[1 - f]
            po = self.xy[own] if own != FREE else np.zeros(2)
            pt = self.xy[other] if other != FREE else np.zeros(2)
            out[f, :m] = np.c_[np.tile(np.eye(2)[f], (m, 1)), self.xy - A, self.xy - B, self.xy - K,
                               (self.xy - po) * (own != FREE), np.full(m, float(own == FREE)), np.arange(m) == own,
                               (self.xy - pt) * (other != FREE), np.full(m, float(other == FREE)), self.wh, self.conf,
                               np.zeros(m)]
            out[f, m, :2], out[f, m, -1] = np.eye(2)[f], 1.0
        return out


def state_of(row, wall: Wall):
    """Four-limb state from a hold_now row (None if a hand is off a known hold or a foot unknown)."""
    s = []
    for j, h in enumerate(row):
        h = str(h)
        if h in wall.index:
            s.append(wall.index[h])
        elif j >= 2 and h == NONE:
            s.append(FREE)
        else:
            return None
    return tuple(s)


def segments_of(out_dir: Path, v: str, labels: pd.DataFrame) -> np.ndarray:
    src = unicodedata.normalize("NFC", Path(json.loads((out_dir / v / "meta.json").read_text(encoding="utf-8"))["source_path"]).name)
    return labels[(labels.file_name == src) & labels.seg_type.isin(["move", "top"])][["start_frame", "end_frame"]].to_numpy()


def observed(out_dir: Path, v: str, wall: Wall, segs: np.ndarray):
    """Start state (first frame inside the segments with both hands on holds for TOP_MIN_FRAMES and feet known), the
    hand and foot holds stayed on, and the move sequence [(limb, hold id)] inside the segments."""
    c = pd.read_parquet(out_dir / v / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
    c = c.assign(h=c.hold_id.where(c.inferred_hold.isna(), c.inferred_hold))
    f = c.frame_idx.to_numpy()[:, None]
    c = c[((f >= segs[:, 0]) & (f <= segs[:, 1])).any(1)]
    w = c.pivot(index="frame_idx", columns="limb", values="h").reindex(columns=LIMBS)
    hands_ok = w[["LH", "RH"]].isin(wall.ids).all(1)
    feet_ok = (w[["LF", "RF"]].isin(wall.ids) | (w[["LF", "RF"]] == NONE)).all(1)
    pair = (w.LH + "|" + w.RH).where(hands_ok)
    run = (pair != pair.shift()).cumsum()
    start = None
    for _, g in pair[hands_ok].groupby(run[hands_ok]):
        ok = g.index[feet_ok.loc[g.index]]
        if len(g) >= TOP_MIN_FRAMES and len(ok):
            r = w.loc[ok[0]]
            start = tuple(wall.index[r[l]] if r[l] in wall.index else FREE for l in LIMBS)
            break
    seen = {}
    for side, ls in (("hand", ["LH", "RH"]), ("foot", ["LF", "RF"])):
        n = c[c.limb.isin(ls) & c.h.isin(wall.ids)].groupby("h").frame_idx.nunique()
        seen[side] = set(n[n >= TOP_MIN_FRAMES].index)
    try:
        m = pd.read_csv(out_dir / v / "experiments/contacts/moves.csv")
        m = m[~m.same_hold.astype(bool)]
        fm = m.contact_frame.to_numpy()[:, None]
        m = m[((fm >= segs[:, 0]) & (fm <= segs[:, 1])).any(1)].sort_values("contact_ms")
        seq = list(zip(m.limb, m.to_hold.astype(str)))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        seq = []
    return start, seen, seq


def edit(a: list, b: list) -> float:
    """Levenshtein distance / the longer length."""
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def feet_between(seq: list) -> list:
    """Foot moves between consecutive hand moves."""
    idx = [i for i, (l, _) in enumerate(seq) if l in ("LH", "RH")]
    return [b - a - 1 for a, b in zip(idx[:-1], idx[1:])]


def b_score(p: np.ndarray, limb: np.ndarray, kind: str, foot_bonus: float) -> np.ndarray:
    """B's score of each (limb, hold) move from its joint log p. A foot has ~4x the candidates of a hand (any hold
    vs the route), so its probability is spread thinner and the most likely plan under-uses feet. limbnorm keeps
    log p(limb) but scores the hold relative to that limb's best: log p(limb) + log p(hold | limb) - max log p(. | limb).
    foot_bonus adds a constant to foot moves."""
    out = p.copy()
    if kind == "limbnorm":
        for l in np.unique(limb):
            m = limb == l
            lse = np.logaddexp.reduce(p[m])
            out[m] = lse + (p[m] - lse) - (p[m] - lse).max()
    return out + foot_bonus * (limb >= 2)


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """ROC AUC by the rank-sum (ties count half); NaN without both classes."""
    pos, neg = label.sum(), (~label).sum()
    if not pos or not neg:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beam", type=int, default=50)
    ap.add_argument("--b-cost", choices=["joint", "limbnorm"], default="joint",
                    help="B's move score: log p(limb, hold), or limbnorm (b_score)")
    ap.add_argument("--foot-bonus", type=float, default=0.0, help="nats added to every foot move's score in B")
    ap.add_argument("--foot-band", action="store_true", help="B: a foot may only go to a hold whose height relative to "
                    "the hands' midpoint is within FOOT_BAND_Q of the training foot moves (no feet at hand height)")
    ap.add_argument("--len-alpha", type=float, default=LEN_ALPHA, help="plans are ranked by cost / n ** this (n moves): 1 = "
                    "per-move cost, which lets cheap shuffles pad a plan; lower values charge length more")
    ap.add_argument("--skip-b", action="store_true", help="skip the B search (AB and the hand plans only)")
    ap.add_argument("--allow-return", action="store_true", help="hand DP: let a hand go straight back to the hold it "
                    "just left (the default bans it: 23%% of dev plans padded to 20 moves that way, F1 unchanged without it). "
                    "CSVs written before 11/11 without _nr allowed it")
    ap.add_argument("--down-q", type=float, default=0.0, help="hand moves may go down by as much as the training hand "
                    "moves' --down-q quantile of height change (e.g. 0.05, like the 95th pct reach limits) instead of the fixed "
                    "DOWN_TOL, which blocks 13%% of real hand moves")
    ap.add_argument("--flat-penalty", type=float, default=0.0, help="B: nats added to a hand move gaining less than "
                    "FLAT_GAIN height (per-move normalisation otherwise pads plans with cheap sideways moves)")
    ap.add_argument("--step-only", action="store_true")
    ap.add_argument("--scorer", choices=["mlp", "linear", "gbdt", "lambdarank"], default="mlp", help="pair scorer of every "
                    "model: the listwise MLP, a listwise linear layer, sklearn histogram gradient boosting (pointwise, 200 "
                    "trees), or LightGBM LambdaRank (one query per sample, 300 trees)")
    ap.add_argument("--hp", default="{}", help='JSON settings: MLP keys of nextmove_holdmodel.HP (hidden, layers, '
                    'dropout, lr, wd), any other key goes to LGBMRanker, e.g. \'{"hidden": 32, "num_leaves": 15}\'')
    ap.add_argument("--lab", help="hold colour file under _nextmove instead of hold_lab.json (e.g. pre_colour/hold_lab.json)")
    ap.add_argument("--match-off", action="store_true", help="same_colour without the low-chroma hue band (the rule before 11/12)")
    ap.add_argument("--history", action="store_true", help="B rows also get the move history of their limb (11/12): moved last, moves "
                    "since it last moved, time since it last moved (moves.csv landings before the sample)")
    ap.add_argument("--feet-route", action="store_true", help="feet move only to route-colour holds too (as hands); a foot "
                    "already off them (smear, air) stays FREE-able as before (11/12, user: feet use the problem's holds)")
    ap.add_argument("--exclude-videos", type=Path, help="text file of video ids left out of training (11/13 hold-out leak "
                    "check: dev videos sharing a wall or problem with a hold-out video)")
    ap.add_argument("--group-map", type=Path, help="CSV video,group overriding the split groups (wall_match.py)")
    ap.add_argument("--no-colour", action="store_true", help="(--step-only) drop the colour features (CIELab distance "
                    "and same-colour flag to the two held holds, colour known) from the pair rows: 11/13 ablation")
    ap.add_argument("--colour-start-only", action="store_true", help="route colour from the start holds only, not the "
                    "top (11/13: mid-climb the top is unknown); the top stays the goal")
    ap.add_argument("--drop-downhold", action="store_true", help="drop the holds downhold_apply.py scores at or over its "
                    "threshold (_nextmove/downhold.json) from every candidate set and plan; moves onto them are lost (11/12)")
    ap.add_argument("--pose", action="store_true", help="B rows also get their limb's pose (11/12): end point minus the body centre "
                    "at the last 3 steps and its last-step velocity (samples.npz pos, as nextmove_factor's limb scorer)")
    ap.add_argument("--split", choices=["all", "dev", "holdout"], default="all",
                    help="dev: leave the hold-out groups (configs/route_holdout.json) out of training and planning; "
                         "holdout: train on all dev groups once and plan only the hold-out videos")
    ap.add_argument("--videos", default="", help="comma-separated video ids: plan only these (models still train on all folds)")
    ap.add_argument("--save-plans", type=Path, help="write every plan and the observed sequence as JSON (route_viz.py)")
    a = ap.parse_args()
    assert not a.no_colour or a.step_only, "--no-colour is a --step-only ablation (route plans build rows themselves)"
    hp = json.loads(a.hp)
    HP.update({k: v for k, v in hp.items() if k in HP})
    lgb_hp = {k: v for k, v in hp.items() if k not in HP}  # anything else goes to LGBMRanker
    print(f"scorer {a.scorer}, epochs {a.epochs}, MLP {HP}, LightGBM extra {lgb_hp}", flush=True)
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    d, holds, lab, hsamples, tops = hand_samples(out_dir, labels)
    if a.drop_downhold:
        dh = json.loads((out_dir / "_nextmove/downhold.json").read_text(encoding="utf-8"))
        n0 = sum(len(hv) for hv in holds.values())
        holds = {v: {k: x for k, x in hv.items() if dh["p"].get(v, {}).get(k, 0.0) < dh["threshold"] or k == tops.get(v, (None,))[0]}
                 for v, hv in holds.items()}  # the labelled top hold is never a downhold
        hsamples = hsamples[[all(str(x) in holds[str(d["video"][i])] for x in (*d["hold_now"][i][:2], d["move_to"][i])) for i in hsamples]]
        print(f"--drop-downhold: {n0 - sum(len(hv) for hv in holds.values())} of {n0} holds dropped (p >= {dh['threshold']:.3f})", flush=True)
    if a.lab:
        lab = json.loads((out_dir / "_nextmove" / a.lab).read_text(encoding="utf-8"))
    if a.match_off:
        import nextmove_goal as NG
        NG.CHROMA_LO = NG.CHROMA_MIN
    hold = set() if a.split == "all" else set(json.loads((ROOT / "configs/route_holdout.json").read_text(encoding="utf-8"))["groups"])
    if a.group_map:  # 11/13 leak check: videos of one wall share a group (wall_match.py names a group holding a hold-out group after it)
        gm = pd.read_csv(a.group_map, dtype=str).set_index("video").group.to_dict()
        d = dict(d)
        d["group"] = np.array([gm.get(str(v), str(g)) for v, g in zip(d["video"], d["group"])])
        print(f"--group-map: {len(set(d['group']))} groups", flush=True)
    excl = set(a.exclude_videos.read_text(encoding="utf-8").split()) if a.exclude_videos else set()
    hsamples = hsamples[[str(d["group"][i]) not in hold and str(d["video"][i]) not in excl for i in hsamples]]
    nm = out_dir / "_nextmove"
    base = pd.read_csv(nm / "baseline_ranks.csv")
    walls = {v: Wall(holds[v], lab.get(v, {})) for v in holds}
    vols = {v: volumes_of(out_dir / v) for v in holds}  # volumes join the route of the holds they carry (11/12)

    # B samples: every before-release move with a full state and a detected target other than the limb's own hold
    moves_of = {}

    def history(v: str, t: float) -> np.ndarray:
        """(4, 3) per limb: moved last, moves since it last moved (/4, capped), seconds since it last moved (/5,
        capped; 1 if never), from the moves that landed before t (the move being predicted lands after t)."""
        if v not in moves_of:
            try:
                m = pd.read_csv(out_dir / v / "experiments/contacts/moves.csv")
                m = m[~m.same_hold.astype(bool)].sort_values("contact_ms")
                moves_of[v] = (m.limb.map({n: j for j, n in enumerate(LIMBS)}).to_numpy(), m.contact_ms.to_numpy(float))
            except (FileNotFoundError, pd.errors.EmptyDataError):
                moves_of[v] = (np.zeros(0, int), np.zeros(0))
        ls, ts = moves_of[v]
        ls, ts = ls[ts < t], ts[ts < t]
        out = np.zeros((4, 3), np.float32)
        for j in range(4):
            hit = np.where(ls == j)[0]
            out[j] = [float(len(ls) and ls[-1] == j), min(len(ls) - 1 - hit[-1], 4) / 4 if len(hit) else 1.0,
                      min((t - ts[hit[-1]]) / 1000, 5) / 5 if len(hit) else 1.0]
        return out

    xb, tb, gb, rows_meta, prev_limb = [], [], [], [], []
    for i, dt in zip(base["sample"].to_numpy(), base.dt_s.to_numpy()):
        v, l = str(d["video"][i]), int(d["move_limb"][i])
        w = walls[v]
        s = state_of(d["hold_now"][i], w)
        k = w.index.get(str(d["move_to"][i]))
        if dt < 0 or s is None or k is None or k == s[l] or str(d["group"][i]) in hold or v in excl:
            continue
        r = w.b_rows(s)
        if a.no_colour:
            r = r[..., :20]  # b_rows columns 20-24 are the colour features
        hist = history(v, float(d["t_ms"][i]))
        if a.history:
            r = np.concatenate([r, np.broadcast_to(hist[:, None], (4, r.shape[1], 3))], -1)
        if a.pose:
            ps = d["pos"][i, :int(d["n_past"]) + 1] * [1, -1]  # (3, 5, 2): 4 limb ends and the body centre, y up
            rel = (ps[:, :4] - ps[:, 4:5]).transpose(1, 0, 2).reshape(4, -1)
            pose = np.nan_to_num(np.c_[rel, ps[-1, :4] - ps[-2, :4]]).astype(np.float32)
            r = np.concatenate([r, np.broadcast_to(pose[:, None], (4, r.shape[1], pose.shape[1]))], -1)
        mask = np.ones((4, len(w.ids)), bool)
        for j in range(4):
            if s[j] != FREE:
                mask[j, s[j]] = False
        xb.append(r[mask]); tb.append(int(mask[:l].sum() + mask[l, :k].sum())); gb.append(d["group"][i])
        rows_meta.append((v, l, s, k, float(d["t_ms"][i]), float(dt)))
        prev_limb.append(int(hist[:, 0].argmax()) if hist[:, 0].any() else -1)
    xB, mB = pack(xb, "cpu")
    tB = torch.tensor(tb)
    foldB = folds_by_group(np.array(gb)) if a.split != "holdout" else np.ones(len(gb), int)  # holdout: all train, fold 0 plans
    fold_of = dict(zip(gb, foldB))
    print(f"B: {len(xb)} samples (hand moves {sum(r[1] < 2 for r in rows_meta)}, foot moves {sum(r[1] >= 2 for r in rows_meta)})", flush=True)

    # A foot model events: one per hand move, the state closest to release; prev feet = the earliest of that move
    meta = pd.DataFrame(rows_meta, columns=["v", "l", "s", "k", "t", "dt"]).assign(rel=lambda x: (x.t + 1000 * x.dt).round(-2))
    xf, tf, ff, fev = [], [], [], []
    events = [(v, rel, k, g.loc[g.dt.idxmin()].s, g.loc[g.dt.idxmax()].s) for (v, l, k, rel), g in meta[meta.l < 2].groupby(["v", "l", "k", "rel"])]
    events.sort(key=lambda e: (e[0], e[1]))
    for j, (v, rel, k, s, first) in enumerate(events):
        prev_ev = events[j - 1] if j and events[j - 1][0] == v and rel - events[j - 1][1] <= PREV_MS else None
        prev = prev_ev[3][2:] if prev_ev else first[2:]  # the feet when the previous hand move left, else 2 s before
        w = walls[v]
        r = w.foot_rows(s[:2], k, prev)
        for f in range(2):
            xf.append(r[f]); tf.append(len(w.ids) if s[2 + f] == FREE else s[2 + f]); ff.append(fold_of[d["group"][np.where(d["video"] == v)[0][0]]])
        fev.append((v, s, (None, None, *prev), k))
    xF, mF = pack(xf, "cpu")
    tF = torch.tensor(tf)
    ff = np.array(ff)
    keep_prev = np.mean([t == (len(w_.ids) if p == FREE else p) for t, p, w_ in
                         zip(tf, [e[2][2 + f] for e in fev for f in range(2)], [walls[e[0]] for e in fev for _ in range(2)])])
    print(f"A foot model: {len(fev)} hand-move releases; the foot is where it was {keep_prev:.0%} of the time", flush=True)

    def train(x, msk, t, tr, seed):
        rows = x[tr][msk[tr]]
        mu, sd = rows.mean(0), rows.std(0) + 1e-9
        if a.scorer == "gbdt":
            # ponytail: pointwise trees (is this pair the target?), softmax over the sample's pairs only at scoring;
            # a listwise ranker (LightGBM lambdarank) if the pointwise version comes close to the MLP
            from sklearn.ensemble import HistGradientBoostingClassifier
            y = torch.zeros(msk[tr].shape, dtype=torch.bool)
            y[torch.arange(len(tr)), t[tr]] = True
            assert (y & msk[tr]).sum() == len(tr)
            model = HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=seed)
            return model.fit(((rows - mu) / sd).numpy(), y[msk[tr]].numpy()), mu, sd
        if a.scorer == "lambdarank":  # listwise trees: one query per sample, its pairs in row order
            from lightgbm import LGBMRanker
            y = torch.zeros(msk[tr].shape, dtype=torch.int32)
            y[torch.arange(len(tr)), t[tr]] = 1
            model = LGBMRanker(**{"objective": "lambdarank", "n_estimators": 300, "learning_rate": 0.05,
                                  "random_state": seed, "n_jobs": 8, "verbose": -1, **lgb_hp})
            return model.fit(((rows - mu) / sd).numpy(), y[msk[tr]].numpy(), group=msk[tr].sum(1).numpy()), mu, sd
        model = fit(((x[tr] - mu) / sd).masked_fill(~msk[tr][..., None], 0), msk[tr], t[tr], a.scorer == "linear", a.epochs, seed)
        return model, mu, sd

    def logp(model, mu, sd, rows):
        z = (torch.from_numpy(np.ascontiguousarray(rows)) - mu) / sd
        if a.scorer in ("gbdt", "lambdarank"):
            s = model.decision_function(z.numpy()) if a.scorer == "gbdt" else model.predict(z.numpy())
            return torch.from_numpy(s).log_softmax(0).numpy()
        with torch.no_grad():
            return scores_of(model, z[None], torch.ones(1, len(z), dtype=torch.bool))[0].log_softmax(0).numpy()

    def geo(w_, s_, l, k):
        """Per (limb l, hold k): distance from the limb, from the other hand (hands) or the hands' midpoint (feet),
        and height above the limb (hands) or the hands' midpoint (feet), as the planner's reach limits use them."""
        P, xy = w_.pos(s_), w_.xy[k]
        mid = P[:2].mean(0)
        oth = np.where((l < 2)[:, None], P[1 - np.minimum(l, 1)], mid)
        return np.c_[np.linalg.norm(xy - P[l], axis=1), np.linalg.norm(xy - oth, axis=1), xy[:, 1] - np.where(l < 2, P[l, 1], mid[1])]

    def planner_ok(g, l, hr, fr, band):
        """The planner's limits (hand: hr + no-down; foot: fr + --foot-band); a FREE hand (NaN) limits nothing."""
        hand = ~(g[:, 0] > hr[0]) & ~(g[:, 1] > hr[1]) & ~(g[:, 2] < -DOWN_TOL)
        foot = ~(g[:, 0] > fr[0]) & ~(g[:, 1] > fr[1]) & ~(g[:, 2] < band[0]) & ~(g[:, 2] > band[1])
        return np.where(l < 2, hand, foot)

    limb = np.array([r[1] for r in rows_meta])
    g_true = np.array([geo(walls[r[0]], r[2], np.array([r[1]]), np.array([r[3]]))[0] for r in rows_meta])
    if a.step_only:
        rank, frank = np.zeros(len(xb), int), np.zeros(len(xf), int)
        conf1, conf5 = np.zeros(len(xb)), np.zeros(len(xb))  # 11/13: top-1 / top-5 probability mass, for abstention
        g_rank, g_drank, g_urank, g_n = (np.zeros(len(xb), int) for _ in range(4))  # 11/13: hold rank given the true limb
        s_auc, pooled, pidx = np.zeros(len(xb)), [], []
        near_auc, d_auc, d_near_auc = (np.full(len(xb), np.nan) for _ in range(3))
        pl_auc, d_pl_auc, pl_n = (np.full(len(xb), np.nan) for _ in range(3))
        blocked = np.zeros((len(xb), 3), bool)  # true pair outside: own reach, other-hand / hands-midpoint reach, height
        # candidate sets for comparison with the team transformer (11/12): holds any limb touched in this video (their
        # 'touched' = the attempt's clicked holds, which always hold the answer), and hands on the planner's route colour
        touched, rsets = {}, {}
        for r in rows_meta:
            touched.setdefault(r[0], set()).update([h for h in r[2] if h != FREE] + [r[3]])
        for v, (top, _) in tops.items():
            segs = segments_of(out_dir, v, labels) if v in walls else []
            st = observed(out_dir, v, walls[v], segs)[0] if len(segs) else None
            if st is not None:
                w = walls[v]
                rsets[v] = {w.index[h] for h in route_holds(holds[v], lab.get(v, {}), (w.ids[st[0]], w.ids[st[1]]), top, volumes=vols[v], colour_top=not a.colour_start_only) if h in w.index}
        t_rank, t_drank, t_n, c_rank, c_n, c_in = (np.full(len(xb), np.nan) for _ in range(6))
        a_rank, a_in = np.full(len(xb), np.nan), np.full(len(xb), np.nan)  # every limb on route-colour holds
        limb_lp = np.full((len(xb), 4), -np.inf)  # log p(limb) = log-sum over that limb's pairs
        joint_lp, pair_limb = [None] * len(xb), [None] * len(xb)
        prev = np.array(prev_limb)
        pred_maj, pred_mk = np.zeros(len(xb), int), np.zeros(len(xb), int)
        for f in range(N_FOLDS):
            tr, te = np.where(foldB != f)[0], np.where(foldB == f)[0]
            pred_maj[te] = np.bincount(limb[tr], minlength=4).argmax()
            mk = np.zeros((5, 4))
            np.add.at(mk, (prev[tr] + 1, limb[tr]), 1)
            pred_mk[te] = mk[prev[te] + 1].argmax(1)  # the commonest next limb after the same previous limb
            th, tf_ = tr[limb[tr] < 2], tr[limb[tr] >= 2]
            hr, fr = np.nanquantile(g_true[th, :2], 0.95, axis=0), np.nanquantile(g_true[tf_, :2], 0.95, axis=0)
            band = np.nanquantile(g_true[tf_, 2], FOOT_BAND_Q)
            gt, h_ = g_true[te], limb[te] < 2
            blocked[te] = np.c_[gt[:, 0] > np.where(h_, hr[0], fr[0]), gt[:, 1] > np.where(h_, hr[1], fr[1]),
                                np.where(h_, gt[:, 2] < -DOWN_TOL, (gt[:, 2] < band[0]) | (gt[:, 2] > band[1]))]
            model, mu, sd = train(xB, mB, tB, tr, a.seed)
            for i in te:
                p = logp(model, mu, sd, xb[i])
                rank[i] = 1 + (p > p[tb[i]]).sum()
                pe = np.sort(np.exp(p - np.logaddexp.reduce(p)))[::-1]
                conf1[i], conf5[i] = pe[0], pe[:5].sum()
                lab_ = np.arange(len(p)) == tb[i]
                s_auc[i] = auc(p, lab_)
                pooled.append((p, lab_))
                pidx.append(np.full(len(p), i, np.int32))
                v_, l_, s_, k_ = rows_meta[i][:4]
                w_ = walls[v_]
                m_ = np.ones((4, len(w_.ids)), bool)
                for j in range(4):
                    if s_[j] != FREE:
                        m_[j, s_[j]] = False
                lj_, kj_ = np.nonzero(m_)
                joint_lp[i], pair_limb[i] = p, lj_
                for j in range(4):
                    if (lj_ == j).any():
                        limb_lp[i, j] = np.logaddexp.reduce(p[lj_ == j])
                dd = np.linalg.norm(w_.xy[kj_] - w_.pos(s_)[lj_], axis=1)  # pair's hold from its limb
                near = dd <= NEAR
                d_auc[i] = auc(-dd, lab_)
                L_ = lj_ == lj_[tb[i]]  # the true limb's pairs: model vs nearest vs nearest-above-first
                up = w_.xy[kj_, 1] > w_.pos(s_)[lj_][:, 1]
                key = dd + 1e3 * ~up
                g_rank[i], g_n[i] = 1 + (p[L_] > p[tb[i]]).sum(), L_.sum()
                g_drank[i], g_urank[i] = 1 + (dd[L_] < dd[tb[i]]).sum(), 1 + (key[L_] < key[tb[i]]).sum()
                if near[lab_].all():
                    near_auc[i], d_near_auc[i] = auc(p[near], lab_[near]), auc(-dd[near], lab_[near])
                ok = planner_ok(geo(w_, s_, lj_, kj_), lj_, hr, fr, band)
                if ok[lab_].all() and ok.sum() > 1:
                    pl_auc[i], d_pl_auc[i], pl_n[i] = auc(p[ok], lab_[ok]), auc(-dd[ok], lab_[ok]), ok.sum()
                T_ = np.isin(kj_, list(touched[v_]))
                t_rank[i], t_drank[i], t_n[i] = 1 + (p[T_] > p[tb[i]]).sum(), 1 + (dd[T_] < dd[tb[i]]).sum(), T_.sum()
                if v_ in rsets:
                    C_ = (lj_ >= 2) | np.isin(kj_, list(rsets[v_]))  # hands on route-colour holds, feet anywhere
                    A_ = np.isin(kj_, list(rsets[v_]))  # feet on them too
                    a_in[i] = A_[tb[i]]
                    if A_[tb[i]]:
                        a_rank[i] = 1 + (p[A_] > p[tb[i]]).sum()
                    c_in[i] = C_[tb[i]]
                    if C_[tb[i]]:
                        c_rank[i], c_n[i] = 1 + (p[C_] > p[tb[i]]).sum(), C_.sum()
            trf, tef = np.where(ff != f)[0], np.where(ff == f)[0]
            fm, fmu, fsd = train(xF, mF, tF, trf, a.seed)
            for i in tef:
                p = logp(fm, fmu, fsd, xf[i])
                frank[i] = 1 + (p > p[tf[i]]).sum()
        pd.DataFrame({"video": [r[0] for r in rows_meta], "limb": limb, "rank": rank, "conf1": conf1, "conf5": conf5,
                      "g_rank": g_rank, "g_drank": g_drank, "g_urank": g_urank, "g_n": g_n}).to_csv(
            nm / f"step_scores_{a.split}_s{a.seed}{'_cs' if a.colour_start_only else ''}{'_nc' if a.no_colour else ''}.csv", index=False)
        print("B joint top-k:", {k: round(np.mean(rank <= k) * 100, 1) for k in (1, 3, 5, 10)},
              "| hand moves top-3", round(np.mean(rank[limb < 2] <= 3) * 100, 1), "| foot moves top-3", round(np.mean(rank[limb >= 2] <= 3) * 100, 1))
        pp, pl = np.concatenate([x for x, _ in pooled]), np.concatenate([y for _, y in pooled])
        np.savez_compressed(nm / f"step_pairs_{a.split}_s{a.seed}{'_cs' if a.colour_start_only else ''}{'_nc' if a.no_colour else ''}.npz",  # 11/13: ROC plots
                            p=pp.astype(np.float32), y=pl, i=np.concatenate(pidx))
        print(f"B ROC AUC: per sample (the true pair against that sample's other pairs) {np.mean(s_auc):.3f}, "
              f"pooled over all samples' pairs {auc(pp, pl):.3f}; recall@k / precision@k (= recall / k): "
              + ", ".join(f"k={k} {np.mean(rank <= k) * 100:.1f} / {np.mean(rank <= k) * 100 / k:.1f}" for k in (1, 3, 5, 10)))
        print(f"mean reciprocal rank (= average precision with one true pair) {np.mean(1 / rank):.3f}")
        print(f"ROC AUC per sample, model vs 'nearer hold scores higher': all pairs {np.mean(s_auc):.3f} vs {np.nanmean(d_auc):.3f}; "
              f"only pairs within {NEAR} statures of their limb (true pair inside: {np.mean(~np.isnan(near_auc)):.0%} of samples) "
              f"{np.nanmean(near_auc):.3f} vs {np.nanmean(d_near_auc):.3f}")
        ins = ~np.isnan(pl_auc)
        print(f"  only pairs the planner allows (hand: 95th pct reach from both hands + no-down; foot: from the foot and the hands' "
              f"midpoint + height band; true pair inside: {ins.mean():.0%} of samples, median {np.nanmedian(pl_n):.0f} pairs kept "
              f"of {np.median([len(x) for x in xb]):.0f}) {np.nanmean(pl_auc):.3f} vs {np.nanmean(d_pl_auc):.3f} | "
              f"hand moves {np.nanmean(pl_auc[limb < 2]):.3f} vs {np.nanmean(d_pl_auc[limb < 2]):.3f}, "
              f"foot moves {np.nanmean(pl_auc[limb >= 2]):.3f} vs {np.nanmean(d_pl_auc[limb >= 2]):.3f}")
        for name, sel, cols in (("hand", limb < 2, ("own reach", "other-hand reach", "no-down")),
                                ("foot", limb >= 2, ("own reach", "hands-midpoint reach", "height band"))):
            b = blocked[sel]
            print(f"  true {name} moves the planner blocks: {b.any(1).mean():.1%} of {sel.sum()} | "
                  + ", ".join(f"{c} {b[:, j].mean():.1%} (only this {(b[:, j] & (b.sum(1) == 1)).mean():.1%})" for j, c in enumerate(cols)))
        topk = lambda r: " ".join(f"@{k} {np.mean(r[~np.isnan(r)] <= k) * 100:.1f}" for k in (1, 3, 5, 10, 20))
        rnd = lambda n: " ".join(f"@{k} {np.mean(np.minimum(k / n[~np.isnan(n)], 1)) * 100:.1f}" for k in (1, 3, 5, 10, 20))
        print(f"TOUCHED holds only (any hold a limb used in this video; the answer is always inside): median "
              f"{np.median([len(t) for t in touched.values()]):.0f} holds per video, {np.nanmedian(t_n):.0f} pairs per sample")
        for name, sel in (("all", limb >= 0), ("hand", limb < 2), ("foot", limb >= 2)):
            print(f"  {name:4s} model {topk(t_rank[sel])} | nearest first {topk(t_drank[sel])} | random {rnd(t_n[sel])} | MRR {np.nanmean(1 / t_rank[sel]):.3f}")
        h_ = (limb < 2) & ~np.isnan(c_in)
        print(f"ROUTE COLOUR for hands (planner's route_holds, feet any hold): {len(rsets)} videos, true hand move on a route hold "
              f"{np.mean(c_in[h_] == 1):.1%} of {h_.sum()}; among those, median {np.nanmedian(c_n[h_]):.0f} pairs | "
              f"hand model {topk(c_rank[h_])} vs no filter on the same samples {topk(np.where(c_in[h_] == 1, rank[h_], np.nan))}")
        f_ = (limb >= 2) & ~np.isnan(a_in)
        print(f"ROUTE COLOUR for feet too: true foot move on a route hold {np.mean(a_in[f_] == 1):.1%} of {f_.sum()} "
              f"(hands {np.mean(a_in[(limb < 2) & ~np.isnan(a_in)] == 1):.1%}) | all limbs on route holds, every sample, a foot "
              f"off them a miss: {topk(np.where(a_in == 1, a_rank, np.inf)[~np.isnan(a_in)])} vs hands only filtered "
              f"{topk(np.where(c_in == 1, c_rank, np.where(limb >= 2, rank, np.inf))[~np.isnan(a_in)])}")
        print("A foot model top-1", round(np.mean(frank == 1) * 100, 1), "top-3", round(np.mean(frank <= 3) * 100, 1),
              "| keep the foot where it was", round(keep_prev * 100, 1))
        # which limb moves (11/12): B's limb = argmax of p(limb) summed over its pairs
        order = np.argsort(-limb_lp, 1)
        pm = np.exp(limb_lp - np.logaddexp.reduce(limb_lp, 1, keepdims=True))
        ok1, ok2 = order[:, 0] == limb, (order[:, :2] == limb[:, None]).any(1)
        hand_p = pm[:, :2].sum(1)
        ok_type = (hand_p >= 0.5) == (limb < 2)
        side = np.where(limb < 2, pm[:, 1] / np.maximum(pm[:, :2].sum(1), 1e-12), pm[:, 3] / np.maximum(pm[:, 2:].sum(1), 1e-12))
        ok_side = (side >= 0.5) == (limb % 2 == 1)
        dts = np.array([r[5] for r in rows_meta])
        print(f"LIMB: model top-1 {ok1.mean():.1%}, top-2 {ok2.mean():.1%} | majority {np.mean(pred_maj == limb):.1%} | "
              f"after-the-previous-limb rule {np.mean(pred_mk == limb):.1%} (previous move known {np.mean(prev >= 0):.0%}) | "
              f"hand or foot {ok_type.mean():.1%} (hand share {np.mean(limb < 2):.0%}), left or right given the right kind "
              f"{ok_side[ok_type].mean():.1%}")
        print("  by time to release: " + ", ".join(f"{lo}-{hi} s {ok1[(dts >= lo) & (dts < hi)].mean():.1%} (n {((dts >= lo) & (dts < hi)).sum()})"
                                                  for lo, hi in ((0, 0.3), (0.3, 1), (1, 9))))
        conf = pm.max(1)
        print("  answer only when sure: " + ", ".join(f"p >= {c}: {np.mean(conf >= c):.0%} of samples, {ok1[conf >= c].mean():.1%} right"
                                                     for c in (0.4, 0.5, 0.6, 0.7) if (conf >= c).any()))
        # the model's hold choice within each limb, with the limb from the previous-limb rule instead (its training
        # folds' frequencies, add-one) or from both (product)
        fused = {"rule limb x model hold": [], "model x rule": []}
        for f in range(N_FOLDS):
            tr, te = np.where(foldB != f)[0], np.where(foldB == f)[0]
            mk = np.ones((5, 4))
            np.add.at(mk, (prev[tr] + 1, limb[tr]), 1)
            lmk = np.log(mk / mk.sum(1, keepdims=True))
            for i in te:
                p = joint_lp[i]
                lj_ = pair_limb[i]
                within = p - limb_lp[i][lj_]
                for name, q in (("rule limb x model hold", within + lmk[prev[i] + 1][lj_]), ("model x rule", p + lmk[prev[i] + 1][lj_])):
                    fused[name].append((i, 1 + (q > q[tb[i]]).sum(), lmk[prev[i] + 1].argmax() if name.startswith("rule") else
                                        np.argmax(limb_lp[i] + lmk[prev[i] + 1])))
        for name, rows in fused.items():
            idx, rk, lp_ = (np.array(x) for x in zip(*rows))
            print(f"  {name}: limb {np.mean(lp_ == limb[idx]):.1%} | joint top-1/3/5/10 " + "/".join(f"{np.mean(rk <= k) * 100:.1f}" for k in (1, 3, 5, 10))
                  + f" | MRR {np.mean(1 / rk):.3f}")
        print("  confusion (rows true LH RH LF RF, cols predicted): " + " | ".join(
            " ".join(f"{np.sum((limb == t) & (order[:, 0] == q)):4d}" for q in range(4)) for t in range(4)))
        return

    # hand model and reach limits as route_plan
    hand = d["move_limb"][hsamples].astype(int)
    hfeats, htargets = [], []
    for r, i in enumerate(hsamples):
        rows, ids_all = [], []
        for h in (0, 1):
            ids, f_ = features(d, i, h, holds, lab, None, None, "cielab")
            rows.append(f_); ids_all += [(h, k) for k in ids]
        hfeats.append(np.concatenate(rows)); htargets.append(ids_all.index((hand[r], str(d["move_to"][i]))))
    xH, mH = pack(hfeats, "cpu")
    tH = torch.tensor(htargets)
    foldH = np.array([fold_of.get(g, 0) for g in d["group"][hsamples]])
    hreach = np.array([f_[j, [6, 7]] for f_, j in zip(hfeats, htargets)])
    foot_rows_meta = [(r, x) for r, x in zip(rows_meta, xb) if r[1] >= 2]
    freach = np.array([[np.linalg.norm(walls[r[0]].xy[r[3]] - walls[r[0]].pos(r[2])[r[1]]),
                        np.linalg.norm(walls[r[0]].xy[r[3]] - walls[r[0]].xy[list(r[2][:2])].mean(0)),
                        walls[r[0]].xy[r[3], 1] - walls[r[0]].xy[list(r[2][:2]), 1].mean()] for r, _ in foot_rows_meta])
    ffold = np.array([fold_of[d["group"][np.where(d["video"] == r[0])[0][0]]] for r, _ in foot_rows_meta])

    group_of_video = dict(zip(d["video"], d["group"]))
    results, saved = [], {}
    only = set(filter(None, a.videos.split(",")))
    for f in range(1 if a.split == "holdout" else N_FOLDS):
        tr = np.where(foldB != f)[0]
        bm, bmu, bsd = train(xB, mB, tB, tr, a.seed)
        fm, fmu, fsd = train(xF, mF, tF, np.where(ff != f)[0], a.seed)
        hm, hmu, hsd = train(xH, mH, tH, np.where(foldH != f)[0], a.seed)
        hr = np.quantile(hreach[foldH != f], 0.95, axis=0)
        fr = np.quantile(freach[ffold != f, :2], 0.95, axis=0)
        band = np.quantile(freach[ffold != f, 2], FOOT_BAND_Q)
        down = -np.nanquantile(g_true[tr[limb[tr] < 2], 2], a.down_q) if a.down_q else DOWN_TOL
        print(f"fold {f}: hand moves may go down {down:.3f} statures", flush=True)
        for v, (top, _) in sorted(tops.items()):
            if only and v not in only:
                continue
            if (str(group_of_video.get(v)) in hold) != (a.split == "holdout") or fold_of.get(group_of_video.get(v), 0) != f:
                continue
            segs = segments_of(out_dir, v, labels)
            if not len(segs):
                continue
            w = walls[v]
            start, seen, obs_seq = observed(out_dir, v, w, segs)
            if start is None or w.ids[start[0]] == top or w.ids[start[1]] == top:
                continue
            hv, col = holds[v], lab.get(v, {})
            route = route_holds(hv, col, (w.ids[start[0]], w.ids[start[1]]), top, volumes=vols[v], colour_top=not a.colour_start_only)
            rset = {w.index[h] for h in route if h in w.index}
            T = w.index[top]
            y = w.xy[:, 1]
            dist = lambda i, j: float(np.linalg.norm(w.xy[i] - w.xy[j]))

            # hand plan (route_plan dp-model@norm)
            cache = {}
            def hmoves(s):
                if s not in cache:
                    ids = [[k for k in route if k != w.ids[s[h]]] for h in (0, 1)]
                    rows = np.concatenate([stance_features(hv, col, w.ids[s[h]], w.ids[s[1 - h]], h, ids[h], None, "cielab") for h in (0, 1)])
                    p = logp(hm, hmu, hsd, rows)
                    pairs = [(h, w.index[k]) for h in (0, 1) for k in ids[h]]
                    cache[s] = [(-lp, (k, s[1]) if h == 0 else (s[0], k)) for (h, k), lp in zip(pairs, p)
                                if dist(k, s[h]) <= hr[0] and dist(k, s[1 - h]) <= hr[1] and y[k] >= y[s[h]] - down]
                return cache[s]
            dp = layered(start[:2], T, hmoves, 20, not a.allow_return)
            hand_plans = [dp[n][1] for n in sorted(dp, key=lambda n: dp[n][0] / n ** a.len_alpha)][:max(TOPK)]
            foot_plans = []
            hand_path = dp[min(dp, key=lambda n: dp[n][0] / n ** a.len_alpha)][1] if dp else None

            plans = {}
            if hand_path:
                plans["hands"] = [(LIMBS[0 if a_[0] != b_[0] else 1], w.ids[b_[0] if a_[0] != b_[0] else b_[1]]) for a_, b_ in zip(hand_path[:-1], hand_path[1:])]
                for kind in ("A-rule", "A-model"):
                    feet, seq = list(start[2:]), []
                    for a_, b_ in zip(hand_path[:-1], hand_path[1:]):
                        h = 0 if a_[0] != b_[0] else 1
                        k = b_[h]
                        if kind == "A-rule":
                            hip = w.xy[list(a_)].mean(0) - (0, HIP_DROP)
                            new = []
                            for ft in range(2):
                                side = (w.xy[:, 0] <= hip[0] + 0.1) if ft == 0 else (w.xy[:, 0] >= hip[0] - 0.1)
                                ok = side & (w.xy[:, 1] < hip[1]) & (np.linalg.norm(w.xy - hip, axis=1) <= LEG)
                                cur = feet[ft]
                                if cur != FREE and ok[cur]:
                                    new.append(cur)
                                else:
                                    new.append(int(np.argmax(np.where(ok, w.xy[:, 1], -np.inf))) if ok.any() else FREE)
                        else:
                            r = w.foot_rows(a_, k, tuple(feet))
                            new = []
                            for ft in range(2):
                                p = logp(fm, fmu, fsd, r[ft])
                                j = int(np.argmax(p))
                                new.append(FREE if j == len(w.ids) else j)
                        for ft in np.argsort([-(w.xy[n_][1] if n_ != FREE else -9) for n_ in new]):
                            if new[ft] != feet[ft] and new[ft] != FREE:
                                seq.append((LIMBS[2 + ft], w.ids[new[ft]]))
                            feet[ft] = new[ft]
                        seq.append((LIMBS[h], w.ids[k]))
                    plans[kind] = seq

            # B: beam search over four-limb states
            nodes = [(start, -1, None)]  # (state, parent, token)
            beam, finished = [(0.0, 0)], []
            for n in range(1, (0 if a.skip_b else N_MAX) + 1):
                cand = {}
                for c, ni in beam:
                    s = nodes[ni][0]
                    r = w.b_rows(s)
                    mask = np.ones((4, len(w.ids)), bool)
                    for j in range(4):
                        if s[j] != FREE:
                            mask[j, s[j]] = False
                    p = logp(bm, bmu, bsd, r[mask])
                    lj, kj = np.nonzero(mask)
                    p = b_score(p, lj, a.b_cost, a.foot_bonus)
                    pos = w.pos(s)
                    hands_mid = pos[:2].mean(0)
                    path_states = set()
                    q = ni
                    while q != -1:
                        path_states.add(nodes[q][0]); q = nodes[q][1]
                    for lp, l, k in zip(p, lj, kj):
                        if l < 2:
                            if k not in rset or dist(k, s[l]) > hr[0] or dist(k, s[1 - l]) > hr[1] or y[k] < y[s[l]] - down:
                                continue
                        elif np.linalg.norm(w.xy[k] - pos[l]) > fr[0] or np.linalg.norm(w.xy[k] - hands_mid) > fr[1]:
                            continue
                        elif a.feet_route and k not in rset:
                            continue
                        elif a.foot_band and not band[0] <= w.xy[k, 1] - hands_mid[1] <= band[1]:
                            continue
                        ns = tuple(k if j == l else s[j] for j in range(4))
                        if ns in path_states:
                            continue
                        cost = c - lp + (a.flat_penalty if l < 2 and y[k] - y[s[l]] < FLAT_GAIN else 0.0)
                        if cost < cand.get(ns, (np.inf,))[0]:
                            cand[ns] = (cost, ni, (LIMBS[l], w.ids[k]))
                if not cand:
                    break
                best = heapq.nsmallest(a.beam, cand.items(), key=lambda kv: kv[1][0])
                beam = []
                for ns, (c, ni, tok) in best:
                    nodes.append((ns, ni, tok))
                    (finished if T in ns[:2] else beam).append((c, len(nodes) - 1) if T not in ns[:2] else (c / n ** a.len_alpha, len(nodes) - 1))
                if not beam:
                    break
            if finished:
                q, seq = min(finished)[1], []
                while nodes[q][1] != -1:
                    seq.append(nodes[q][2]); q = nodes[q][1]
                plans["B"] = seq[::-1]

            # AB: A's hand moves in their order, the foot moves before each chosen with B's model (beam search)
            if hand_path:
                sched = [(0, b_[0]) if a_[0] != b_[0] else (1, b_[1]) for a_, b_ in zip(hand_path[:-1], hand_path[1:])]
                nodes = [(start, 0, 0, -1, None)]  # (state, next hand move, foot moves since the last hand move, parent, token)
                beam, done = [(0.0, 0)], []
                for n in range(1, len(sched) * (MAX_FEET + 1) + 1):
                    cand = {}
                    for c, ni in beam:
                        s, i, nf = nodes[ni][:3]
                        mask = np.ones((4, len(w.ids)), bool)
                        for j in range(4):
                            if s[j] != FREE:
                                mask[j, s[j]] = False
                        lj, _ = np.nonzero(mask)
                        p = b_score(logp(bm, bmu, bsd, w.b_rows(s)[mask]), lj, a.b_cost, a.foot_bonus)
                        at = np.full(mask.shape, -1)
                        at[mask] = np.arange(mask.sum())
                        l, k = sched[i]
                        opts = [(p[at[l, k]] if at[l, k] >= 0 else -np.inf, l, k, i + 1, 0)]
                        if nf < MAX_FEET:
                            pos = w.pos(s)
                            hands_mid = pos[:2].mean(0)
                            for fl in (2, 3):
                                for k2 in np.nonzero(mask[fl])[0]:
                                    if np.linalg.norm(w.xy[k2] - pos[fl]) > fr[0] or np.linalg.norm(w.xy[k2] - hands_mid) > fr[1]:
                                        continue
                                    if a.feet_route and k2 not in rset:
                                        continue
                                    if a.foot_band and not band[0] <= w.xy[k2, 1] - hands_mid[1] <= band[1]:
                                        continue
                                    opts.append((p[at[fl, k2]], fl, k2, i, nf + 1))
                        for lp, l_, k_, i_, nf_ in opts:
                            if not np.isfinite(lp):
                                continue
                            ns = tuple(k_ if j == l_ else s[j] for j in range(4))
                            if c - lp < cand.get((ns, i_), (np.inf,))[0]:
                                cand[(ns, i_)] = (c - lp, ni, (LIMBS[l_], w.ids[k_]), nf_)
                    if not cand:
                        break
                    beam = []
                    for (ns, i_), (c, ni, tok, nf_) in heapq.nsmallest(a.beam, cand.items(), key=lambda kv: kv[1][0]):
                        nodes.append((ns, i_, nf_, ni, tok))
                        (done if i_ == len(sched) else beam).append((c / n ** a.len_alpha if i_ == len(sched) else c, len(nodes) - 1))
                    if not beam:
                        break
                for _, q in sorted(done)[:max(TOPK)]:  # the best completions, for the top-k / AUC metrics
                    seq_ = []
                    while nodes[q][3] != -1:
                        seq_.append(nodes[q][4]); q = nodes[q][3]
                    foot_plans.append(seq_)
                if done:
                    q, seq = min(done)[1], []
                    while nodes[q][3] != -1:
                        seq.append(nodes[q][4]); q = nodes[q][3]
                    plans["AB"] = seq[::-1]

            tgt_h = seen["hand"] - {w.ids[start[0]], w.ids[start[1]], top}
            tgt_f = seen["foot"] - {w.ids[x] for x in start[2:] if x != FREE}
            # 11/13 (user) baselines and bounds on the same targets, scored like the plans (set recall / precision):
            # greedy = the lower hand to the nearest reachable route hold above it until the top (hands only);
            # random = as many route holds as AB's plan holds (hands, then feet from the feet' candidate holds);
            # oracle-k = that many true holds among the candidates (precision 1); oracle-colour = every true hold
            # among them (the most any route-colour plan can recall).
            s_, seq_ = tuple(start[:2]), []
            for _ in range(60):
                if T in s_:
                    break
                mv = None
                for h in sorted((0, 1), key=lambda h: y[s_[h]]):
                    c_ = [k for k in rset if k not in s_ and y[k] > y[s_[h]] and dist(k, s_[h]) <= hr[0] and dist(k, s_[1 - h]) <= hr[1]]
                    if c_:
                        mv = (h, min(c_, key=lambda k: dist(k, s_[h])))
                        break
                if mv is None:
                    break
                s_ = (mv[1], s_[1]) if mv[0] == 0 else (s_[0], mv[1])
                seq_.append((LIMBS[mv[0]], w.ids[mv[1]]))
            if T in s_:
                plans["greedy"] = seq_
            if plans.get("AB") is not None:
                ex_h = {w.ids[start[0]], w.ids[start[1]], top}
                ex_f = {w.ids[x] for x in start[2:] if x != FREE}
                k_h = len({h for l, h in plans["AB"] if l in ("LH", "RH")} - ex_h)
                k_f = len({h for l, h in plans["AB"] if l in ("LF", "RF")} - ex_f)
                pool_h = sorted(set(route) - ex_h)
                pool_f = sorted((set(route) if a.feet_route else set(w.ids)) - ex_f)
                rng_ = np.random.default_rng(a.seed * 100003 + len(results))
                plans["random"] = ([("LH", h) for h in rng_.choice(pool_h, min(k_h, len(pool_h)), replace=False)]
                                   + [("LF", h) for h in rng_.choice(pool_f, min(k_f, len(pool_f)), replace=False)])
                in_h, in_f = sorted(tgt_h & set(pool_h)), sorted(tgt_f & set(pool_f))
                plans["oracle-k"] = [("LH", h) for h in in_h[:k_h]] + [("LF", h) for h in in_f[:k_f]]
                plans["oracle-colour"] = [("LH", h) for h in in_h] + [("LF", h) for h in in_f]
            row = {"video": v, "fold": f, "top_label": bool(tops[v][1]), "n_hand_seen": len(tgt_h), "n_foot_seen": len(tgt_f), "obs_moves": len(obs_seq),
                   "obs_feet_between": float(np.mean(feet_between(obs_seq))) if len(feet_between(obs_seq)) else np.nan}
            if hand_path:  # shuffling diagnostics: A-B-A returns, any stance visited twice
                row |= {"hands_returns": sum(x == z for x, z in zip(hand_path, hand_path[2:])),
                        "hands_revisit": len(hand_path) - len(set(hand_path))}
            for name, seq in plans.items():
                hs = {h for l, h in seq if l in ("LH", "RH")} - {w.ids[start[0]], w.ids[start[1]], top}
                fs = {h for l, h in seq if l in ("LF", "RF")} - {w.ids[x] for x in start[2:] if x != FREE}
                fb = feet_between(seq)
                row |= {f"{name}_ok": True, f"{name}_moves": len(seq),
                        f"{name}_hand_recall": len(tgt_h & hs) / len(tgt_h) if tgt_h else np.nan,
                        f"{name}_hand_precision": len(tgt_h & hs) / len(hs) if hs else np.nan,
                        f"{name}_foot_recall": len(tgt_f & fs) / len(tgt_f) if tgt_f else np.nan,
                        f"{name}_foot_precision": len(tgt_f & fs) / len(fs) if fs else np.nan,
                        f"{name}_feet_between": float(np.mean(fb)) if fb else np.nan,
                        f"{name}_edit": edit(seq, obs_seq) if obs_seq else np.nan,
                        f"{name}_edit_limbs": edit([l for l, _ in seq], [l for l, _ in obs_seq]) if obs_seq else np.nan}
            excl_h = {w.ids[start[0]], w.ids[start[1]], top}
            excl_f = {w.ids[x] for x in start[2:] if x != FREE}
            sets = {"hand": [{w.ids[x] for st in p_ for x in st} - excl_h for p_ in hand_plans],
                    "foot": [{h for l, h in sq if l in ("LF", "RF")} - excl_f for sq in foot_plans]}
            for side, tgt, excl in (("hand", tgt_h, excl_h), ("foot", tgt_f, excl_f)):
                if not tgt:
                    continue
                for K in TOPK:
                    u = set().union(*sets[side][:K]) if sets[side] else set()
                    row |= {f"k{K}_{side}_R": len(tgt & u) / len(tgt), f"k{K}_{side}_P": len(tgt & u) / len(u) if u else np.nan}
                cands = [h for h in w.ids if h not in excl]
                if sets[side]:
                    row[f"{side}_auc"] = auc(np.array([sum(h in st for st in sets[side]) for h in cands], float),
                                             np.array([h in tgt for h in cands]))
            results.append(row)
            ts = pd.read_parquet(out_dir / v / "experiments/contacts/contacts.parquet", columns=["frame_idx", "timestamp_ms"])
            ts = ts[ts.frame_idx.between(*segs[np.argmin(segs[:, 0])])].timestamp_ms
            saved[v] = {"t_ms": float(ts.min()) if len(ts) else 0.0,
                        "start": [w.ids[x] if x != FREE else None for x in start], "top": top, "route": route,
                        "plans": plans, "observed": obs_seq, "seen_hand": sorted(seen["hand"]), "seen_foot": sorted(seen["foot"])}
        print(f"fold {f} done", flush=True)
    if a.save_plans:
        a.save_plans.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    t = pd.DataFrame(results)
    t.to_csv(nm / f"route_feet{'_sel' if only else ''}{'' if a.split == 'all' else '_' + a.split}_b{a.beam}_s{a.seed}{'' if a.b_cost == 'joint' else '_' + a.b_cost}{f'_fb{a.foot_bonus:g}' if a.foot_bonus else ''}{'_band' if a.foot_band else ''}{f'_flat{a.flat_penalty:g}' if a.flat_penalty else ''}{'_skipb' if a.skip_b else ''}{'_ret' if a.allow_return else ''}{f'_dq{a.down_q:g}' if a.down_q else ''}{'' if a.len_alpha == LEN_ALPHA else f'_a{a.len_alpha:g}'}{'' if a.scorer == 'mlp' else '_' + a.scorer}{'_nodh' if a.drop_downhold else ''}{'_fr' if a.feet_route else ''}{'_cs' if a.colour_start_only else ''}{'_' + a.exclude_videos.stem if a.exclude_videos else ''}{''.join(f'_{k}{v}' for k, v in hp.items())}{'' if a.epochs == 30 else f'_ep{a.epochs}'}.csv", index=False)
    print(f"{len(t)} videos; observed hand holds median {t.n_hand_seen.median():.0f}, foot holds {t.n_foot_seen.median():.0f}, "
          f"moves {t.obs_moves.median():.0f}, foot moves between hand moves mean {t.obs_feet_between.mean():.2f}")
    if "k1_hand_R" in t:
        rows = {}
        for side in ("hand", "foot"):
            for K in TOPK:
                r, pr = t[f"k{K}_{side}_R"].dropna(), t[f"k{K}_{side}_P"]
                rows[f"{side} k={K}"] = {"recall": r.mean(), "precision": pr.mean(), "F1": (2 * pr.fillna(0) * t[f"k{K}_{side}_R"]
                                         / (pr.fillna(0) + t[f"k{K}_{side}_R"])).fillna(0).mean()}
            rows[f"{side} ROC AUC"] = {"recall": t[f"{side}_auc"].mean(), "precision": np.nan, "F1": t[f"{side}_auc"].notna().sum()}
        print("hand plans: union of the k best hand DP plans; foot plans: union of the k best AB completions (fixed hands). "
              "ROC AUC row: mean per-video AUC (score = how many of the 10 plans use the hold), F1 column = videos counted")
        print(pd.DataFrame(rows).T.round(3).to_string())
    names = ["hands", "A-rule", "A-model", "B", "AB"]
    cols = ["ok", "moves", "hand_recall", "hand_precision", "foot_recall", "foot_precision", "feet_between", "edit", "edit_limbs"]
    print(pd.DataFrame({n: {c: (t[f"{n}_{c}"].eq(True).mean() if c == "ok" else t[f"{n}_{c}"].median() if c == "moves"
                                else t[f"{n}_{c}"].mean()) if f"{n}_{c}" in t else np.nan for c in cols} for n in names}).T.round(3).to_string())


if __name__ == "__main__":
    main()
