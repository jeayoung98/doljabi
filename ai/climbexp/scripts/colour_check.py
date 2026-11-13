"""Compare hold colour files and route-colour rules without colour labels (11/12).

Per video with a start and a top. Hand holds = holds a hand stayed on >= TOP_MIN_FRAMES inside the labelled segments,
start and top left out; route share = route holds / all holds (a looser reading lets more in).
Rules for the route colour:
  start+top   route_plan.route_holds (start and top colours, a disagreeing one dropped)
  contacts    the colour the held holds agree on most: each hand hold (and start, top) is a candidate reference, scored
              by the frames of the holds same_colour with it; the route = holds same_colour with the best one
Honest split: the contacts rule only sees the hand holds whose first contact is in the first half of the climb (plus
start and top), and every rule is scored on the hand holds first touched in the second half. 'all' scores on every
hand hold with the contacts rule seeing all of them (in-sample, optimistic).
Usage (server): python scripts/colour_check.py --config <root>/config.yaml --labels lab_labels.csv --lab hold_lab.json --lab hold_lab_robust.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import load_config
import nextmove_goal as NG
from nextmove_goal import TOP_MIN_FRAMES, hand_samples, read_labels, same_colour
from route_feet import Wall, observed, segments_of
from route_plan import route_holds, volumes_of


def contacts_route(hv: dict, col: dict, frames: dict) -> set:
    """frames: hold id -> contact frames (the references). Holds same_colour with the best-agreed reference."""
    refs = [h for h in frames if h in col]
    if not refs:
        return set()
    score = {r: sum(n for h, n in frames.items() if h in col and same_colour(col[r], col[h])) for r in refs}
    best = col[max(refs, key=lambda r: (score[r], frames[r]))]
    return {k for k in hv if k in col and same_colour(col[k], best)}  # held holds are not added (else 'all' is 100%)


def hand_contacts(out_dir: Path, v: str, segs: np.ndarray, ids: set) -> pd.DataFrame:
    """hold id -> first frame and number of frames a hand was on it (inside the segments), >= TOP_MIN_FRAMES."""
    c = pd.read_parquet(out_dir / v / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
    c = c.assign(h=c.hold_id.where(c.inferred_hold.isna(), c.inferred_hold))
    f = c.frame_idx.to_numpy()[:, None]
    c = c[((f >= segs[:, 0]) & (f <= segs[:, 1])).any(1) & c.limb.isin(["LH", "RH"]) & c.h.isin(ids)]
    g = c.groupby("h").frame_idx.agg(first="min", n="nunique")
    return g[g.n >= TOP_MIN_FRAMES]


def demo() -> None:
    red, red2, grey, green = [120, 190, 170], [125, 185, 165], [128, 128, 128], [150, 90, 150]
    hv = {k: None for k in "abcdg"}
    col = {"a": red, "b": red2, "c": grey, "d": green, "g": red}
    # two red holds held long, one grey misread held briefly: the route is the reds
    assert contacts_route(hv, col, {"a": 30, "b": 20, "c": 10}) == {"a", "b", "g"}
    dull, purple, grey = [100, 133, 123], [100, 150, 105], [100, 129, 128]  # chroma ~7 and ~32, hue ~315 both; grey ~1
    assert same_colour(dull, purple) and not same_colour(grey, purple)  # 11/12 default band
    lo = NG.CHROMA_LO; NG.CHROMA_LO = NG.CHROMA_MIN
    assert not same_colour(dull, purple)  # the rule before 11/12
    NG.CHROMA_LO = lo
    print("demo ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--lab", action="append", default=[], help="file name under _nextmove/")
    ap.add_argument("--match", action="append", help="same_colour low-chroma band 'CHROMA_LO,HUE_LOW[,HUE_MAX]', 'default' "
                    "(5,25 since 11/12) or 'off' (the rule before); repeat to compare")
    ap.add_argument("--contact-labels", type=Path, help="contact_labels.csv from contact_label_page.py")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    a.match = a.match or ["default"]
    if a.demo:
        return demo()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    _, holds, _, _, tops = hand_samples(out_dir, labels)
    obs = {}
    vols = {v: volumes_of(out_dir / v) for v in holds}
    for v, (top, _) in sorted(tops.items()):
        segs = segments_of(out_dir, v, labels) if v in holds else []
        if not len(segs):
            continue
        w = Wall(holds[v], {})
        start, _, _ = observed(out_dir, v, w, segs)
        if start is None:
            continue
        st = (w.ids[start[0]], w.ids[start[1]])
        hc = hand_contacts(out_dir, v, segs, set(w.ids)).drop(index=[*st, top], errors="ignore")
        mid = (segs[:, 0].min() + segs[:, 1].max()) / 2
        obs[v] = (st, top, hc, mid)
    print(f"{len(obs)} videos with a start and a top; hand holds {sum(len(o[2]) for o in obs.values())}, "
          f"in the second half {sum((o[2]['first'] > o[3]).sum() for o in obs.values())}")
    lab_rows = None
    if a.contact_labels:  # contact_label_kit answers: mid-climb holds a person saw the hand on (start / top left out)
        cl = pd.read_csv(a.contact_labels, dtype=str)
        cl = cl[cl.answer.str.fullmatch("[1-8]") & cl.video.isin(list(obs))]
        lab_rows = [(r.video, r.answer_hold) for r in cl.itertuples()
                    if r.answer_hold not in {*obs[r.video][0], obs[r.video][1]} and r.assigned not in {*obs[r.video][0], obs[r.video][1]}]
    for name, match in ((n, m) for n in a.lab for m in a.match):
        lo, hue_low, *hue_max = [float(x) for x in match.split(",")] if match not in ("off", "default") else (
            [NG.CHROMA_MIN, NG.HUE_MAX] if match == "off" else [5.0, 25.0])
        NG.CHROMA_LO, NG.HUE_LOW, NG.HUE_MAX = lo, hue_low, hue_max[0] if hue_max else 20.0
        lab = json.loads((out_dir / "_nextmove" / name).read_text(encoding="utf-8"))
        res = {}
        if lab_rows:
            on = [h in set(route_holds(holds[v], lab.get(v, {}), *obs[v][:2], volumes=vols[v])) for v, h in lab_rows]
            print(f"{name} match {match}: labelled mid-climb hand holds on the start+top route {np.mean(on):.1%} of {len(on)}")
        for v, (st, top, hc, mid) in obs.items():
            col, hv = lab.get(v, {}), holds[v]
            ends = {h: TOP_MIN_FRAMES for h in (*st, top)}
            early, late = hc[hc["first"] <= mid], hc[hc["first"] > mid]
            routes = {"start+top": (set(route_holds(hv, col, st, top, volumes=vols[v])), hc.index, late.index),
                      "contacts": (contacts_route(hv, col, ends | early.n.to_dict()) | {*st, top}, None, late.index),
                      "contacts, all (in-sample)": (contacts_route(hv, col, ends | hc.n.to_dict()) | {*st, top}, hc.index, None)}
            for rule, (route, every, second) in routes.items():
                r = res.setdefault(rule, {"all": [0, 0], "second": [0, 0], "share": []})
                for key, hs in (("all", every), ("second", second)):
                    if hs is not None:
                        r[key][0] += len(set(hs) & route); r[key][1] += len(hs)
                r["share"].append(len(route) / len(hv))
        print(f"{name} match {match}")
        for rule, r in res.items():
            pct = lambda k: f"{r[k][0] / r[k][1]:.1%} of {r[k][1]}" if r[k][1] else "-"
            print(f"  {rule:26s} hand holds on route: all {pct('all')}, second half {pct('second')} | route share median {np.median(r['share']):.0%}")


if __name__ == "__main__":
    main()
