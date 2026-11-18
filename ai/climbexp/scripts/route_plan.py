"""Hand route from the start holds to the top hold: shortest path over hand stances, scored against the video.

State: the holds the left and right hand are on. A move takes one hand to another hold of the route (the other
hand's hold included: matching) within reach: no further from the other hand's hold, nor from the moving hand's own,
than the --reach-q quantile (default 0.95) of the training moves (summed -log p otherwise favours one long jump to
the top). The route is the start and top holds and the holds of their colour (--colour-rule):
  hue : in CIELab (hold_lab.json is OpenCV 8-bit Lab: L x 2.55, a and b + 128), two chromatic holds (chroma >=
        CHROMA_MIN) match when their hue angles differ by at most HUE_MAX degrees, two achromatic ones (black, grey,
        white) when their lightness differs by at most L_MAX; a chromatic and an achromatic hold never match.
        An eye check of 30 observed holds the old rule dropped: half were the route colour, with lightness (shade,
        chalk) the difference, hue within a few degrees; holds of another colour differed by 50-80 degrees.
  lab8: the first rule, 8-bit Lab distance < ROUTE_LAB to a start hold (lightness weighs 2.55 times)
The plan ends when a hand reaches the top hold.
Planners:
  model     : Dijkstra, move cost -log p(hand, hold | stance) of nextmove_goal's stance model (softmax over the route
              moves of the state), trained on the other folds' samples
  model+low : the same with the hand part replaced by the training folds' "lower hand moves" rate
              (p(hold | hand) from the model, p(hand) = rate for the lower hand, 1 - rate for the other)
  fewest    : fewest moves, ties to the shorter reach
  model-greedy: no planning: the model's most likely reachable move to a stance not visited yet, until the top or
              MAX_STEPS (what the step model alone would do)
  greedy    : the lower hand to the nearest route hold above it, until the top or MAX_STEPS
  dp-*      : layered DP, the cheapest plan with exactly n moves (summed cost; the shortest-path planners above favour
              few moves, observed climbs take more). Moves may not take a hand down by more than DOWN_TOL, so a plan
              cannot fill n by going back and forth. dp-model: cost -log p as model; dp-dist: cost = hand travel.
              @obs: n = observed holds + 1 (each new hold needs a move, the top one more; a lower bound since contacts
              are often unknown), the fair comparison of plan quality; @pred: n = height from the start holds to the
              top / the training moves' median height gain; @norm: the n with the lowest cost per move
              (cost / n ** LEN_ALPHA, length normalisation as in beam search), needing nothing but the model
The start is the first two-hand stance held for TOP_MIN_FRAMES frames; the observed holds are those a hand stays on
for TOP_MIN_FRAMES frames (--segments: both only inside the labelled 'move' and 'top' segments). Hand contacts are unknown much of the time, so observed holds are an incomplete answer:
recall (observed holds the plan uses) is the main score, precision (planned holds observed) a lower bound; the
colour filter's own recall of the observed holds bounds every planner. Start and top holds are left out of both
(every plan has them). Per video, then averaged.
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
import torch

from climbexp.config import ROOT, load_config
from nextmove_baselines import N_FOLDS, folds_by_group
from nextmove_factor import ROUTE_LAB
from nextmove_goal import TOP_MIN_FRAMES, features, hand_samples, read_labels, same_colour, stance_features
from nextmove_holdmodel import fit, pack, scores_of

MAX_STEPS, N_MAX, DOWN_TOL, LEN_ALPHA = 40, 20, 0.05, 1.0


def video_stances(bundle: Path, hv: dict, segments: np.ndarray | None = None) -> tuple[tuple | None, set]:
    """First two-hand stance held TOP_MIN_FRAMES frames, and every hold a hand stays on that long; only inside
    segments ([start, end] frame rows) if given."""
    c = pd.read_parquet(bundle / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
    c = c[c.limb.isin(["LH", "RH"])].assign(h=lambda x: x.hold_id.where(x.inferred_hold.isna(), x.inferred_hold))
    if segments is not None:
        f = c.frame_idx.to_numpy()[:, None]
        c = c[((f >= segments[:, 0]) & (f <= segments[:, 1])).any(1)]
    w = c.pivot(index="frame_idx", columns="limb", values="h").reindex(columns=["LH", "RH"])
    known = w.isin(list(hv)).all(1)
    pair = (w.LH + "|" + w.RH).where(known)
    run = (pair != pair.shift()).cumsum()
    start = None
    for _, g in pair[known].groupby(run[known]):
        if len(g) >= TOP_MIN_FRAMES:
            start = tuple(g.iloc[0].split("|")); break
    n = c[c.h.isin(list(hv))].groupby("h").frame_idx.nunique()
    return start, set(n[n >= TOP_MIN_FRAMES].index)


VOL_RATIO, NOTCH_FILL, NOTCH_SHARE, TOUCH, VOL_MIN = 2.0, 0.5, 0.3, 0.25, 4.0


def carried(hs: list) -> dict:
    """Outline id -> ids of the holds on it, for outlines carrying any: the volumes (11/12, user: an outline carrying
    other holds is a volume; size alone is not, big holds pass 1% of the frame). h is on V (V >= VOL_RATIO x h's area):
      inside: h's centre is in V's outline. A big hold detected twice (whole + a piece) passes too; harmless for
              the route: the piece is the big hold's colour, so either both are on the route or neither (a same-colour
              guard dropped 4 of 19 true volumes for 8 such pieces on the labelled frames, 11/12);
      edge:   a hold on V's edge is a separate mask that cuts a notch into V's outline. The notches (V's convex hull
              minus V) h lies in are >= NOTCH_FILL covered by holds, >= NOTCH_SHARE of h's area is in them and >= TOUCH
              of h's boundary lies next to V. A big concave hold's hollow is mostly bare wall: it fails the fill.
    Outlines under VOL_MIN x the median outline area of the video are not volumes (small pieces carrying smaller ones;
    on the labelled frames 4 kept 18 of 19 true volumes and dropped 6 of 13 false, 11/12).
    ponytail: polygons only (holes of the masks are gone); a volume carrying no detected hold stays a hold."""
    import cv2
    P = {h["hold_id"]: np.asarray(h["polygon_px"], np.float32) for h in hs if h.get("polygon_px") and len(h["polygon_px"]) >= 3}
    area = {k: cv2.contourArea(p) for k, p in P.items()}
    floor = VOL_MIN * np.median(list(area.values())) if area else 0.0
    lo = {k: p.min(0) for k, p in P.items()}; hi = {k: p.max(0) for k, p in P.items()}
    out = {}
    for v, pv in P.items():
        if area[v] < floor:
            continue
        d = max(3.0, 0.03 * np.sqrt(area[v]))
        o, end = lo[v] - d, hi[v] + d
        cand = [k for k in P if k != v and area[k] * VOL_RATIO <= area[v] and (lo[k] <= end).all() and (hi[k] >= o).all()]
        if not cand:
            continue
        shape = tuple(np.ceil(end - o).astype(int)[::-1] + 1)
        fill = lambda p: cv2.fillPoly(np.zeros(shape, np.uint8), [np.round(p - o).astype(np.int32)], 1).astype(bool)
        vm = fill(pv)
        notch = fill(cv2.convexHull(pv)[:, 0]) & ~vm
        n, lab = cv2.connectedComponents(notch.astype(np.uint8))
        masks = {k: fill(P[k]) for k in cand}
        held = np.bincount(lab[np.logical_or.reduce(list(masks.values())) & notch], minlength=n)
        good = held >= NOTCH_FILL * np.bincount(lab.ravel(), minlength=n)
        good[0] = False
        near = cv2.dilate(vm.astype(np.uint8), np.ones((2 * int(d) + 1,) * 2, np.uint8)).astype(bool)
        on = set()
        for k in cand:
            m = masks[k]
            if cv2.pointPolygonTest(pv, tuple(map(float, P[k].mean(0))), False) >= 0:
                on.add(k)
            elif m.any() and (good[lab] & m).sum() >= NOTCH_SHARE * m.sum():
                edge = cv2.polylines(np.zeros(shape, np.uint8), [np.round(P[k] - o).astype(np.int32)], True, 1).astype(bool)
                if (edge & near).sum() >= TOUCH * edge.sum():
                    on.add(k)
        if on:
            out[v] = on
    return out


def volumes_of(bundle: Path) -> dict:
    """volume id -> ids of the holds on it (carried, on holds.json)."""
    return carried(json.loads((bundle / "holds.json").read_text(encoding="utf-8")))


def route_holds(hv: dict, col: dict, start: tuple, top: str, rule: str = "hue", volumes: dict | None = None,
                colour_top: bool = True) -> list:
    """The route: start, top and the holds of their colour; plus (11/12, user) every volume carrying one of those
    holds whatever its own colour (volumes: volumes_of). colour_top=False (11/13): the colour from the start holds only
    (mid-climb the top is not known; the top hold stays in the route as the goal)."""
    if rule == "lab8":
        ref = [col[h] for h in start if h in col]
        match = lambda k: min(np.linalg.norm(np.subtract(col[k], r)) for r in ref) < ROUTE_LAB
    else:  # the top hold as a reference too: start holds are often hidden by the body when their colour is read
        ref = [col[h] for h in ((*start, top) if colour_top else start) if h in col]
        # A reference no other one agrees with is dropped when some do agree: a start hold read under a hand or
        # chalk comes out grey and would let every grey, black and white hold into a red route.
        agree = [r for i, r in enumerate(ref) if any(same_colour(r, o) for j, o in enumerate(ref) if j != i)]
        ref = agree or ref
        match = lambda k: any(same_colour(col[k], r) for r in ref)
    keep = {k for k in hv if k in col and ref and match(k)} | set(start) | {top}
    keep |= {v for v, on in (volumes or {}).items() if v in hv and on & keep}
    return sorted(keep)


def dijkstra(start: tuple, top: str, moves) -> list | None:
    """moves(state) -> [(cost, new_state)]; the cheapest state path to any state holding top."""
    best, prev, heap = {start: 0.0}, {}, [(0.0, start)]
    while heap:
        c, s = heapq.heappop(heap)
        if c > best[s]:
            continue
        if top in s:
            path = [s]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            return path[::-1]
        for w, ns in moves(s):
            if c + w < best.get(ns, np.inf):
                best[ns], prev[ns] = c + w, s
                heapq.heappush(heap, (c + w, ns))
    return None


def layered(start: tuple, top: str, moves, n_max: int, no_return: bool = False) -> dict:
    """n -> (cost, the cheapest state path with exactly n moves that reaches top at its last move), states holding
    top ending a path, for every n <= n_max that has one. no_return: a move may not lead back to the state before
    the last one (a hand straight back to the hold it just left); the DP then runs over (previous, current) pairs."""
    key0 = (None, start)
    layer, hist, best = {key0: (0.0, None)}, [{key0: (0.0, None)}], {}
    for n in range(1, n_max + 1):
        nxt = {}
        for (p, s), (c, _) in layer.items():
            if top in s:
                continue
            for w, ns in moves(s):
                if no_return and ns == p:
                    continue
                key = (s if no_return else None, ns)
                if c + w < nxt.get(key, (np.inf,))[0]:
                    nxt[key] = (c + w, (p, s))
        if not nxt:
            break
        hist.append(nxt)
        layer = nxt
        ends = [k for k in nxt if top in k[1]]
        if ends:
            path = [min(ends, key=lambda k: nxt[k][0])]
            cost = nxt[path[0]][0]
            for k in range(n, 0, -1):
                path.append(hist[k][path[-1]][1])
            best[n] = (cost, [k[1] for k in path[::-1]])
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--segments", action="store_true", help="start stance and observed holds only inside the labelled "
                    "'move' and 'top' segments (needs --labels): no route reading on the floor, down-climbing or retries")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reach-q", type=float, default=0.95)
    ap.add_argument("--colour-rule", choices=["hue", "lab8"], default="hue")
    ap.add_argument("--feat-colour", choices=["cielab", "lab8"], default="cielab", help="the step model's colour columns")
    a = ap.parse_args()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    assert not a.segments or labels is not None, "--segments needs --labels"
    d, holds, lab, samples, tops = hand_samples(out_dir, labels)
    hand = d["move_limb"][samples].astype(int)
    feats, targets = [], []
    for r, i in enumerate(samples):
        rows, ids_all = [], []
        for h in (0, 1):
            ids, f = features(d, i, h, holds, lab, None, None, a.feat_colour)
            rows.append(f); ids_all += [(h, k) for k in ids]
        feats.append(np.concatenate(rows)); targets.append(ids_all.index((hand[r], str(d["move_to"][i]))))
    x, m = pack(feats, "cpu")
    t = torch.tensor(targets)
    sample_group = d["group"][samples]
    fold_s = folds_by_group(sample_group)
    fold_of = dict(zip(sample_group, fold_s))
    reach_d = np.array([f[j, [6, 7]] for f, j in zip(feats, targets)])  # target to the moving / other hand's hold
    gain = np.array([f[j, 3] for f, j in zip(feats, targets)])  # height gain of the moving hand
    lower_s = np.array([int(holds[str(d["video"][i])][str(d["hold_now"][i][1])][1] > holds[str(d["video"][i])][str(d["hold_now"][i][0])][1]) for i in samples])

    group_of_video = dict(zip(d["video"], d["group"]))
    videos = []
    for v, (top, _) in sorted(tops.items()):
        segs = None
        if a.segments:
            src = unicodedata.normalize("NFC", Path(json.loads((out_dir / v / "meta.json").read_text(encoding="utf-8"))["source_path"]).name)
            segs = labels[(labels.file_name == src) & labels.seg_type.isin(["move", "top"])][["start_frame", "end_frame"]].to_numpy()
            if not len(segs):
                continue
        start, seen = video_stances(out_dir / v, holds[v], segs)
        if start is not None and top not in start and len(seen - set(start) - {top}) >= 2:
            videos.append((v, start, seen, top))
    print(f"{len(samples)} training moves; {len(videos)} videos with a start stance, a top hold and >= 2 other observed holds", flush=True)

    rows = []
    for f in range(N_FOLDS):
        tr = np.where(fold_s != f)[0]
        rows_tr = x[tr][m[tr]]
        mu, sd = rows_tr.mean(0), rows_tr.std(0) + 1e-9
        model = fit(((x[tr] - mu) / sd).masked_fill(~m[tr][..., None], 0), m[tr], t[tr], False, a.epochs, a.seed)
        reach = np.quantile(reach_d[tr], a.reach_q, axis=0)
        low_rate = float(np.mean(hand[tr] == lower_s[tr]))
        step = float(np.median(gain[tr]))
        for v, start, seen, top in videos:
            g = group_of_video[v]
            if fold_of.get(g, 0) != f:  # a group without training moves is planned once, with fold 0's model
                continue
            hv, col = holds[v], lab.get(v, {})
            route = route_holds(hv, col, start, top, a.colour_rule)
            y = {k: -hv[k][1] for k in route}
            cache = {}

            def logp(s):  # (hand, hold) -> log p over the state's route moves, and log p(hold | hand)
                if s not in cache:
                    ids = [[k for k in route if k != s[h]] for h in (0, 1)]
                    fs = [stance_features(hv, col, s[h], s[1 - h], h, ids[h], None, a.feat_colour) for h in (0, 1)]
                    z = (torch.from_numpy(np.concatenate(fs)) - mu) / sd
                    with torch.no_grad():
                        sc = scores_of(model, z[None], torch.ones(1, len(z), dtype=torch.bool))[0]
                    joint = sc.log_softmax(0).numpy()
                    n0 = len(ids[0])
                    cond = np.r_[sc[:n0].log_softmax(0).numpy(), sc[n0:].log_softmax(0).numpy()]
                    pairs = [(h, k) for h in (0, 1) for k in ids[h]]
                    cache[s] = (pairs, joint, cond)
                return cache[s]

            new = lambda s, h, k: (k, s[1]) if h == 0 else (s[0], k)
            dist = lambda a_, b_: np.hypot(hv[a_][0] - hv[b_][0], hv[a_][1] - hv[b_][1])
            ok = lambda s, h, k: dist(k, s[h]) <= reach[0] and dist(k, s[1 - h]) <= reach[1]
            low = lambda s: int(y[s[1]] < y[s[0]])  # the lower hand of the stance (RH = 1)
            planners = {
                "model": lambda s: [(-lp, new(s, h, k)) for (h, k), lp in zip(logp(s)[0], logp(s)[1]) if ok(s, h, k)],
                "model+low": lambda s: [(-(lc + np.log(low_rate if h == low(s) else 1 - low_rate)), new(s, h, k))
                                        for (h, k), lc in zip(logp(s)[0], logp(s)[2]) if ok(s, h, k)],
                "fewest": lambda s: [(1 + 1e-3 * dist(k, s[h]), new(s, h, k)) for h in (0, 1) for k in route
                                     if k != s[h] and ok(s, h, k)],
            }
            paths = {name: dijkstra(start, top, mv) for name, mv in planners.items()}
            s, path = start, [start]  # greedy
            for _ in range(MAX_STEPS):
                h = low(s)
                up = [k for k in route if k != s[h] and y[k] > y[s[h]]]
                if not up:
                    break
                s = new(s, h, min(up, key=lambda k: dist(k, s[h])))
                path.append(s)
                if top in s:
                    break
            paths["greedy"] = path if top in path[-1] else None
            s, path = start, [start]
            for _ in range(MAX_STEPS):
                opts = [(lp, new(s, h, k)) for (h, k), lp in zip(logp(s)[0], logp(s)[1]) if ok(s, h, k) and new(s, h, k) not in path]
                if not opts:
                    break
                s = max(opts)[1]
                path.append(s)
                if top in s:
                    break
            paths["model-greedy"] = path if top in path[-1] else None
            target = seen - set(start) - {top}  # every plan ends on the top: it would count for all
            up = lambda s, h, k: ok(s, h, k) and y[k] >= y[s[h]] - DOWN_TOL
            n_obs = len(target) + 1
            n_pred = max(1, int(round((y[top] - np.mean([y[h] for h in start])) / step)))
            dp_model = layered(start, top, lambda s: [(-lp, new(s, h, k)) for (h, k), lp in zip(logp(s)[0], logp(s)[1])
                                                      if up(s, h, k)], N_MAX)
            dp_dist = layered(start, top, lambda s: [(dist(k, s[h]), new(s, h, k)) for h in (0, 1) for k in route
                                                     if k != s[h] and up(s, h, k)], N_MAX)
            n_norm = min(dp_model, key=lambda n: dp_model[n][0] / n ** LEN_ALPHA) if dp_model else None
            pick = lambda dp, n: dp[n][1] if n in dp else None
            paths |= {"dp-model@obs": pick(dp_model, n_obs), "dp-model@pred": pick(dp_model, n_pred), "dp-dist@obs": pick(dp_dist, n_obs),
                      "dp-model@norm": pick(dp_model, n_norm)}
            row = {"video": v, "fold": f, "n_route": len(route), "n_seen": len(target), "n_obs": n_obs, "n_pred": n_pred, "n_norm": n_norm,
                   "filter_recall": len(target & set(route)) / len(target)}
            for name, p in paths.items():
                used = {k for st in p for k in st} - set(start) - {top} if p else set()
                row |= {f"{name}_ok": p is not None, f"{name}_moves": len(p) - 1 if p else np.nan,
                        f"{name}_recall": len(target & used) / len(target) if p else 0.0,
                        f"{name}_precision": len(target & used) / len(used) if used else np.nan}
            rows.append(row)
        print(f"fold {f} done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out_dir / f"_nextmove/route_plan_q{a.reach_q:g}_{a.colour_rule}{'_seg' if a.segments else ''}_{a.feat_colour}_s{a.seed}.csv", index=False)
    print(f"reach (quantile {a.reach_q:g} of training moves, statures): from the moving hand {reach[0]:.2f}, from the other hand {reach[1]:.2f}")
    print(f"{len(t)} videos; route holds median {t.n_route.median():.0f}, observed holds (start excluded) median {t.n_seen.median():.0f}; "
          f"colour filter keeps {t.filter_recall.mean():.0%} of the observed holds")
    print(pd.DataFrame({n: {"reached top": t[f"{n}_ok"].mean(), "recall": t[f"{n}_recall"].mean(),
                            "precision": t[f"{n}_precision"].mean(), "moves (median)": t[f"{n}_moves"].median()}
                        for n in ("model", "model+low", "fewest", "model-greedy", "greedy", "dp-model@obs", "dp-dist@obs",
                                  "dp-model@pred", "dp-model@norm")}).T.round(3).to_string())
    sp = t[["n_obs", "n_pred", "n_norm"]].corr("spearman").n_obs
    print(f"moves: observed lower bound median {t.n_obs.median():.0f}; from height median {t.n_pred.median():.0f} (Spearman with "
          f"observed {sp.n_pred:.2f}); per-move cost median {t.n_norm.median():.0f} (Spearman {sp.n_norm:.2f})")


if __name__ == "__main__":
    main()
