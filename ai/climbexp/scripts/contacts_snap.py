"""Build a processed root whose hand contacts are snapped to the route colour (11/13, user), from an existing root.

Per video with a start stance and a top (as colour_check.py): every hand contact frame (LH, RH; hold_id or
inferred_hold) on a hold outside the start holds' colour (route_plan.route_holds, colour_top=False) moves to the
nearest route-colour hold within --radius x the video's median hold size (contact_snap.snap; 1.5 fixed 4 and broke 0
of 105 labelled contacts). Feet and videos without a start are kept as they are. States and moves are derived again.
Every other bundle file is hard-linked, and _nextmove/hold_lab.json is copied (same holds, same colours).
Afterwards: stance_corpus.py, nextmove_dataset.py, nextmove_baselines.py, route_feet.py on <out>/config.yaml.
The new answers lean on the colour filter by construction: their route-colour shares are not evidence.
Usage (server): python scripts/contacts_snap.py --config <root>/config.yaml --labels lab_labels.csv --out <new root>
"""
import argparse
import json
import os
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import yaml

from climbexp.config import load_config
from climbexp.contacts import NONE, UNKNOWN, contact_states, extract_moves
from contact_snap import snap
from nextmove_goal import hand_samples, read_labels
from route_feet import Wall, observed, segments_of
from route_plan import route_holds


def snap_contacts(c: pd.DataFrame, route: set, xy: dict, size: float, r: float) -> tuple[pd.DataFrame, int]:
    """Hand rows' hold_id / inferred_hold snapped; returns the table and the number of changed frames."""
    c = c.copy()
    hand = c.limb.isin(["LH", "RH"])
    n = 0
    for col in ("hold_id", "inferred_hold"):
        m = hand & c[col].notna() & ~c[col].isin([NONE, UNKNOWN])
        new = c.loc[m, col].map(lambda h: snap(h, route, xy, size, r))
        n += int((new != c.loc[m, col]).sum())
        c.loc[m, col] = new
    return c, n


def demo() -> None:
    c = pd.DataFrame({"limb": ["LH", "LF", "RH"], "hold_id": ["a", "a", UNKNOWN], "inferred_hold": [None, None, "a"]})
    out, n = snap_contacts(c, {"b"}, {"a": (0, 0), "b": (1, 0)}, 1.0, 1.5)
    assert out.hold_id.tolist() == ["b", "a", UNKNOWN] and out.inferred_hold.tolist() == [None, None, "b"] and n == 2
    print("demo ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--radius", type=float, default=1.5)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    src_root = Path(load_config(a.config)["paths"]["output_dir"])
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    raw["paths"]["output_dir"] = str(out)
    (out / "config.yaml").write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out / "_nextmove").mkdir(exist_ok=True)
    shutil.copy(src_root / "_nextmove" / "hold_lab.json", out / "_nextmove" / "hold_lab.json")
    labels = read_labels(a.labels)
    _, holds, lab, _, tops = hand_samples(src_root, labels)
    frames = snapped_videos = 0
    for bundle in sorted(p for p in src_root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        v, target = bundle.name, out / bundle.name
        for f in bundle.rglob("*"):
            if f.is_file() and "experiments/contacts" not in f.relative_to(bundle).as_posix():
                (target / f.relative_to(bundle)).parent.mkdir(parents=True, exist_ok=True)
                if not (target / f.relative_to(bundle)).exists():
                    os.link(f.resolve(), target / f.relative_to(bundle))
        cdir = bundle / "experiments/contacts"
        if not (cdir / "contacts.parquet").exists():
            continue
        (target / "experiments/contacts").mkdir(parents=True, exist_ok=True)
        c = pd.read_parquet(cdir / "contacts.parquet")
        segs = segments_of(src_root, v, labels) if v in tops and v in holds else []
        start = None
        if len(segs):
            w = Wall(holds[v], {})
            start, _, _ = observed(src_root, v, w, segs)
        if start is not None:
            st, top = (w.ids[start[0]], w.ids[start[1]]), tops[v][0]
            route = set(route_holds(holds[v], lab.get(v, {}), st, top, colour_top=False))
            size = float(np.median([np.sqrt(x[2] * x[3]) for x in holds[v].values()]))
            c, n = snap_contacts(c, route, {h: holds[v][h][:2] for h in holds[v]}, size, a.radius)
            frames += n; snapped_videos += n > 0
        c.to_parquet(target / "experiments/contacts/contacts.parquet", index=False)
        contact_states(c).to_csv(target / "experiments/contacts/states.csv", index=False)
        extract_moves(c).to_csv(target / "experiments/contacts/moves.csv", index=False)
        for name in ("summary.json",):
            if (cdir / name).exists() and not (target / "experiments/contacts" / name).exists():
                shutil.copy(cdir / name, target / "experiments/contacts" / name)
    print(f"snapped {frames} hand contact frames in {snapped_videos} videos (radius {a.radius})")


if __name__ == "__main__":
    main()
