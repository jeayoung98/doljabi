"""Compare route planners on the same videos across seeds (route_feet.py CSVs).

Each --variant is name=glob:planner (planner = a column prefix of the CSVs: B, A-rule, hands); the glob's files are
its seeds. Only videos present in every file count. A plan that did not reach the top is a failure: recall 0 and
F1 0 (dropping it would keep only the easy videos); precision, foot moves between hand moves and the sequence edit
distance are over the plans that reached the top, with the top rate next to them. Rows: mean +- std over seeds.
Split into videos with a labelled 'top' segment (the climber topped out: the plan's goal is the real top) and the
others (fall or cut short: the goal is the highest hold a hand reached).
"""
import argparse
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd


def f1(p: pd.Series, r: pd.Series) -> pd.Series:
    return (2 * p * r / (p + r)).where((p + r) > 0, 0.0)


def metrics(t: pd.DataFrame, plan: str) -> dict:
    ok = t[f"{plan}_ok"].eq(True) if f"{plan}_ok" in t else pd.Series(False, index=t.index)
    out = {"top": ok.mean()}
    for side in ("hand", "foot"):
        r = t.get(f"{plan}_{side}_recall", pd.Series(np.nan, index=t.index)).where(ok, 0.0)
        p = t.get(f"{plan}_{side}_precision", pd.Series(np.nan, index=t.index)).where(ok)
        out |= {f"{side}_R": r.mean(), f"{side}_P": p.mean(), f"{side}_F1": f1(p.fillna(0), r.fillna(0)).where(ok, 0.0).mean()}
    moves = t.loc[ok, f"{plan}_moves"] if ok.any() else pd.Series(dtype=float)
    out |= {"moves": moves.median(), "moves>=20": (moves >= 20).mean() if len(moves) else np.nan,
            "feet_btw": t.loc[ok, f"{plan}_feet_between"].mean() if ok.any() else np.nan,
            "edit": t.loc[ok, f"{plan}_edit"].mean() if ok.any() else np.nan}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", action="append", required=True, help="name=glob:planner")
    a = ap.parse_args()
    runs = {}
    for v in a.variant:
        name, rest = v.split("=", 1)
        pattern, plan = rest.rsplit(":", 1)
        files = sorted(glob(pattern))
        assert files, f"no files for {name}: {pattern}"
        runs[name] = (plan, [pd.read_csv(f) for f in files])
    common = set.intersection(*(set(t.video) for _, ts in runs.values() for t in ts))
    any_t = next(iter(runs.values()))[1][0].set_index("video")
    topped = {v for v in common if bool(any_t.loc[v, "top_label"])} if "top_label" in any_t else set(common)
    obs = any_t.loc[sorted(common), "obs_feet_between"].mean()
    for subset, vids in (("all", common), ("topped", topped), ("not topped", common - topped)):
        if not vids:
            continue
        rows = {}
        for name, (plan, ts) in runs.items():
            m = pd.DataFrame([metrics(t[t.video.isin(vids)].reset_index(drop=True), plan) for t in ts])
            rows[name] = {k: f"{m[k].mean():.3f}" + (f" ±{m[k].std():.3f}" if len(m) > 1 else "") for k in m}
            rows[name]["seeds"] = len(ts)
        print(f"== {subset}: {len(vids)} videos (observed foot moves between hand moves {obs:.2f} over all)")
        print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
