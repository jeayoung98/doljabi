"""Do failed attempts make moves the hold model finds unlikely? Success vs failure on the labelled gym set.

Labelled videos are the numbered gym clips, NNK_<code>: NN route, code letter 1 S (topped) / F (failed),
trailing V = stuck at the start (Notion "영상 분류 코드"). Each landed move is scored once, at the last sample
before its release (smallest move_dt_s >= 0), with the out-of-fold hold model (holdmodel_ranks_mlp.csv):
  surprise = -(log p(true hold) + log n_candidates), i.e. nats worse than picking uniformly (negative = better).
Whole routes sit in one fold, so success and failure clips of a route are scored by a model that never saw it.
Only the ascent counts: moves released before the CM high point (rolling median of CM height). After it come
retreat moves (climbing down, F*D and S*D alike) that the model, trained mostly on upward moves, finds unusual.
Compares per-video mean surprise S vs F (route-matched permutation: labels shuffled among a route's clips), and
the last landed moves of the ascent vs earlier ones (the failing move itself never lands, so it is absent).
"""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config

LABEL = re.compile(r"^(\d{2})\d_([SF])[DJ][01](V?)_")


def high_point_ms(com: pd.DataFrame, window: int = 15) -> float:
    """Time of the highest CM (smallest image y), after a rolling median that ignores single-frame spikes."""
    y = com.com_y_px.rolling(window, center=True, min_periods=1).median()
    return float(com.timestamp_ms.iloc[int(np.nanargmin(y.to_numpy()))])


def moves_table(d: dict, ranks: pd.DataFrame, model: str, high_ms: dict) -> pd.DataFrame:
    """One row per labelled landed move: route, outcome, rank, surprise, order from the end of the attempt."""
    r = ranks[ranks.dt_s >= 0].assign(video=lambda x: d["video"][x["sample"]], limb=lambda x: d["move_limb"][x["sample"]],
                                      to=lambda x: d["move_to"][x["sample"]])
    r["release_ms"] = (d["t_ms"][r["sample"]] + 1000 * r.dt_s).round(-1)
    r = r.sort_values("dt_s").drop_duplicates(["video", "limb", "to", "release_ms"])  # last sample before release
    label = r.video.str.extract(LABEL)
    r = r.assign(route=label[0], outcome=label[1], stuck_start=label[2] == "V").dropna(subset=["outcome"])
    r = r[r.release_ms <= r.video.map(high_ms)]
    r["surprise"] = -(r[f"{model}_logp"] + np.log(r.n_candidates))
    r["from_end"] = r.groupby("video").release_ms.rank(ascending=False, method="first").astype(int) - 1
    return r.rename(columns={model: "rank"})[["video", "route", "outcome", "stuck_start", "limb", "release_ms",
                                              "from_end", "rank", "surprise"]]


def route_permutation(videos: pd.DataFrame, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """Mean F - S per-video surprise over routes with both outcomes, and its two-sided p (labels shuffled in route)."""
    both = videos.groupby("route").outcome.transform("nunique") == 2
    v = videos[both]
    if v.empty:
        return np.nan, np.nan

    def stat(outcome: pd.Series) -> float:
        g = v.assign(o=outcome.to_numpy()).groupby(["route", "o"]).surprise.mean().unstack()
        return float((g["F"] - g["S"]).mean())

    rng = np.random.default_rng(seed)
    observed = stat(v.outcome)
    null = [stat(v.groupby("route").outcome.transform(lambda s: rng.permutation(s.to_numpy()))) for _ in range(n)]
    return observed, float(np.mean(np.abs(null) >= abs(observed)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--model", default="mlp")
    args = parser.parse_args()
    processed = Path(load_config(args.config)["paths"]["output_dir"])
    root = processed / "_nextmove"
    d = dict(np.load(root / "samples.npz"))
    high_ms = {v: high_point_ms(pd.read_parquet(processed / v / "experiments/com/com.parquet"))
               for v in set(d["video"]) if LABEL.match(v)}
    moves = moves_table(d, pd.read_csv(root / f"holdmodel_ranks_{args.model}.csv"), args.model, high_ms)
    moves.to_csv(root / "failure_moves.csv", index=False)

    videos = moves.groupby(["video", "route", "outcome", "stuck_start"], as_index=False).agg(
        n_moves=("rank", "size"), surprise=("surprise", "mean"), top3=("rank", lambda x: np.mean(x <= 3)))
    print(videos.sort_values(["route", "outcome"]).round(2).to_string(index=False))
    print("\nby outcome (moves pooled):")
    print(moves.groupby("outcome").agg(videos=("video", "nunique"), moves=("rank", "size"),
                                       surprise=("surprise", "mean"), top3=("rank", lambda x: np.mean(x <= 3))).round(3).to_string())
    diff, p = route_permutation(videos)
    print(f"\nroute-matched F - S per-video surprise: {diff:+.3f} nats, permutation p = {p:.3f} "
          f"(routes with both: {sorted(videos.groupby('route').filter(lambda g: g.outcome.nunique() == 2).route.unique())})")
    print("\nlast landed moves vs earlier (mean surprise, n):")
    moves["position"] = np.where(moves.from_end < 2, "last 2", "earlier")
    print(moves.pivot_table(index="outcome", columns="position", values="surprise", aggfunc=["mean", "size"]).round(3).to_string())


if __name__ == "__main__":
    main()
