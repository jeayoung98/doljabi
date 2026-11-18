"""Generate synthetic stance/move data judged for several bodies per scenario (see climbexp.synth).

Example: python scripts/gen_synth.py --scenarios 2000 --workers 12 --out data/synth/v1_3
Writes part_*.parquet (one per chunk) so an interrupted run keeps finished parts.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from climbexp.synth import BODY_TYPES, scenario_rows


def chunk(seeds, rep=0, archetypes=False, n_bodies=6):
    rows = []
    for s in seeds:
        rows += scenario_rows(int(s), BODY_TYPES if archetypes else None, rep=rep, n_bodies=n_bodies)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", type=int, default=2000)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("data/synth/v1_3"))
    ap.add_argument("--rep", type=int, default=0, help="same walls and moves, fresh judge samples (label noise check)")
    ap.add_argument("--archetypes", action="store_true", help="judge the 6 v1 body types instead of random bodies")
    ap.add_argument("--n-bodies", type=int, default=6, help="random bodies per scenario")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.start_seed, a.start_seed + a.scenarios))
    parts = [seeds[i:i + a.chunk] for i in range(0, len(seeds), a.chunk)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, rows in enumerate(pool.map(partial(chunk, rep=a.rep, archetypes=a.archetypes, n_bodies=a.n_bodies), parts)):
            name = a.out / f"part_{parts[k][0]:07d}.parquet"
            pd.DataFrame(rows).to_parquet(name, index=False)
            print(f"{k + 1}/{len(parts)} {name.name} rows={len(rows)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
