"""Our automatic estimates (detected holds, RTMW joints, contacts) as the teammate's label_pose table (11/12), so their
next-move transformer (tf_curve.py) and kNN run on our data unchanged, and team_cross.py runs our model on the same rows.

One row per move inside the team's labelled segments (moves.csv of the contacts step, other hold, travel >= --min-arm
arm lengths), state A = the frame before release with both hands on holds and both feet known (our step samples' rule).
Limb ends: the hold centre for a limb on a hold (their clicks sit on holds), else the joint (index finger / toe tip);
B = A with the moved limb on its target hold. Contacts: 0 hold, 1 wall (a foot on no hold), 2 air (a hand on no hold),
3 unknown. Frame: A's body centre (com.parquet) in arm lengths (median shoulder-elbow-wrist of the video), y down.
Split: our route hold-out groups (configs/route_holdout.json) are the test (test_v2_videos.txt), the rest train.
holds_route.json (their HOLDS=route): --route colour = our start+top route colour holds with volumes (route_plan), all =
every detected hold. Writes moves.npz, moves.csv, test_v2_videos.txt, test_v2_excluded.txt, holds_route.json, out/<v>.npz.
Usage (server): python scripts/team_table.py --config <root>/config.yaml --labels lab_labels.csv --out <dir>/run [--route all]
"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from nextmove_goal import hand_samples, read_labels
from route_feet import Wall, observed, segments_of
from route_plan import route_holds, volumes_of

LIMBS = ["LH", "RH", "LF", "RF"]
END = {"LH": "left_index", "RH": "right_index", "LF": "left_foot_index", "RF": "right_foot_index"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--route", choices=["colour", "all"], default="colour")
    ap.add_argument("--min-arm", type=float, default=0.3)
    a = ap.parse_args()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    d, holds, lab, _, tops = hand_samples(out_dir, labels)
    group = dict(zip(d["video"].astype(str), d["group"].astype(str)))
    hold_out = set(json.loads((ROOT / "configs/route_holdout.json").read_text(encoding="utf-8"))["groups"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "out").mkdir(exist_ok=True)
    rows, route = [], {}
    for v in sorted(holds):
        segs = segments_of(out_dir, v, labels)
        b = out_dir / v
        if not len(segs) or not (b / "experiments/contacts/moves.csv").exists():
            continue
        meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
        H, W = int(meta["height"]), int(meta["width"])
        np.savez(a.out / "out" / f"{v}.npz", hw=np.array([H, W]))
        hs = {h["hold_id"]: np.asarray(h["center_px"], float) for h in json.loads((b / "holds.json").read_text(encoding="utf-8"))}
        w = Wall(holds[v], lab.get(v, {}))
        if a.route == "all":
            ids = list(hs)
        else:
            st = observed(out_dir, v, w, segs)[0] if v in tops else None
            ids = route_holds(holds[v], lab.get(v, {}), (w.ids[st[0]], w.ids[st[1]]), tops[v][0], volumes=volumes_of(b)) if st else []
        if ids:
            route[v] = {"holds": [[hs[h][0] / W, hs[h][1] / H] for h in ids if h in hs]}
        sk = pd.read_parquet(b / "skeleton.parquet", columns=["frame_idx", "landmark_name", "x_px", "y_px"])
        piv = sk.pivot_table(index="frame_idx", columns="landmark_name", values=["x_px", "y_px"])
        seg = lambda p, q: np.hypot(piv["x_px"][p] - piv["x_px"][q], piv["y_px"][p] - piv["y_px"][q])
        arm = float(np.nanmedian(np.r_[seg("left_shoulder", "left_elbow") + seg("left_elbow", "left_wrist"),
                                      seg("right_shoulder", "right_elbow") + seg("right_elbow", "right_wrist")]))
        com = pd.read_parquet(b / "experiments/com/com.parquet", columns=["frame_idx", "com_x_px", "com_y_px"]).set_index("frame_idx")
        c = pd.read_parquet(b / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
        c = c.assign(h=c.hold_id.where(c.inferred_hold.isna(), c.inferred_hold)).pivot(index="frame_idx", columns="limb", values="h")
        try:
            m = pd.read_csv(b / "experiments/contacts/moves.csv")
        except pd.errors.EmptyDataError:  # no moves in this video
            continue
        m = m[~m.same_hold.astype(bool) & m.to_hold.isin(list(hs))]
        fm = m.contact_frame.to_numpy()[:, None]
        m = m[((fm >= segs[:, 0]) & (fm <= segs[:, 1])).any(1)]
        for r in m.itertuples():
            fa = int(r.release_frame) - 1
            if fa not in c.index or fa not in com.index or fa not in piv.index:
                continue
            state = [str(c.loc[fa].get(l)) for l in LIMBS]
            if not all(s in hs for s in state[:2]) or not all(s in hs or s == "none" for s in state[2:]):
                continue
            ct = np.array([0 if s in hs else (2 if j < 2 else 1) for j, s in enumerate(state)], np.int8)
            pt = lambda j: np.array([piv["x_px"][END[LIMBS[j]]].get(fa, np.nan), piv["y_px"][END[LIMBS[j]]].get(fa, np.nan)])
            ea = np.array([hs[state[j]] if ct[j] == 0 else pt(j) for j in range(4)])
            l = LIMBS.index(r.limb)
            eb = ea.copy(); eb[l] = hs[r.to_hold]
            if np.isnan(ea).any() or np.linalg.norm(eb[l] - ea[l]) / arm < a.min_arm:
                continue
            cb = ct.copy(); cb[l] = 0
            o = com.loc[fa, ["com_x_px", "com_y_px"]].to_numpy(float)
            mv = np.zeros(4, bool); mv[l] = True
            rows.append(dict(v=v, fa=fa, fb=int(r.contact_frame), ea=(ea - o) / arm, eb=(eb - o) / arm, ca=ct, cb=cb, mv=mv,
                             arm=arm, com=o, split="test" if group.get(v) in hold_out else "train"))
    n = len(rows)
    nan_click = lambda e, ct: np.where((ct == 0)[:, None], e, np.nan)
    np.savez(a.out / "moves.npz", row_id=np.array([f"{r['v']}_m{i:04d}" for i, r in enumerate(rows)]),
             end_a=np.array([r["ea"] for r in rows]), end_b=np.array([r["eb"] for r in rows]),
             click_a=np.array([nan_click(r["ea"], r["ca"]) for r in rows]), click_b=np.array([nan_click(r["eb"], r["cb"]) for r in rows]),
             ct_a=np.array([r["ca"] for r in rows]), ct_b=np.array([r["cb"] for r in rows]), moved=np.array([r["mv"] for r in rows]),
             arm_px=np.array([r["arm"] for r in rows]), com_a_px=np.array([r["com"] for r in rows], np.float32),
             split=np.array([r["split"] for r in rows]), ok_label=np.ones(n, bool), ok_body=np.ones(n, bool))
    with open(a.out / "moves.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["row_id", "video_id", "attempt_id", "move_type", "from_frame", "to_frame", "split"])
        for i, r in enumerate(rows):
            wr.writerow([f"{r['v']}_m{i:04d}", r["v"], r["v"], "move", r["fa"], r["fb"], r["split"]])
    test = sorted({r["v"] for r in rows if r["split"] == "test"})
    for name in ("test_v2_videos.txt", "test_v2_excluded.txt"):
        (a.out / name).write_text("\n".join(test) + "\n", encoding="utf-8")
    (a.out / "holds_route.json").write_text(json.dumps(route), encoding="utf-8")
    print(f"{n} rows from {len({r['v'] for r in rows})} videos; test {sum(r['split'] == 'test' for r in rows)} rows in {len(test)} videos; "
          f"route holds ({a.route}) for {len(route)} videos, median {np.median([len(x['holds']) for x in route.values()]):.0f}")


if __name__ == "__main__":
    main()
