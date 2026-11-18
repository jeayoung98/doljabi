"""Redo the contact experiment of every bundle with other contact parameters, into a parallel processed root.

Pose, CM, holds and camera stay as they are (hard links); only experiments/contacts is recomputed, so a comparison
between roots isolates the contact rule. Default: the trunk/head/thigh occlusion rule (contacts.body_occluded).
Writes <out>/<video>/ and <out>/config.yaml; run stance_corpus.py and the nextmove_* scripts on it afterwards.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from climbexp.config import ROOT, load_config
from climbexp.contact_experiment import run_contact_experiment

LINKED = ("meta.json", "holds.json", "camera.parquet", "skeleton.parquet", "limbs.parquet",
          "experiments/com/com.parquet", "experiments/com/summary.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--params", default='{"occlusion": true}', help="contact parameters as JSON")
    ap.add_argument("--holds-from", type=Path, help="take holds.json from this processed root instead (e.g. the "
                    "fine-tuned holds of data/processed_lab_seg); bundles it lacks are skipped")
    ap.add_argument("--part", default="0/1", help="k/n: this worker takes every n-th bundle from k")
    a = ap.parse_args()
    k, n = map(int, a.part.split("/"))
    root, out = Path(load_config(a.config)["paths"]["output_dir"]), a.out.resolve()
    params = json.loads(a.params)
    out.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    raw["paths"]["output_dir"] = str(out)
    (out / "config.yaml").write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    for bundle in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))[k::n]:
        src, target = bundle.resolve(), out / bundle.name
        if (target / "experiments/contacts/moves.csv").exists() or not (src / "experiments/com/com.parquet").exists():
            continue
        if a.holds_from and not (a.holds_from / bundle.name / "holds.json").exists():
            print(bundle.name, "skipped: no holds in --holds-from", flush=True)
            continue
        for name in LINKED:
            if a.holds_from and name == "holds.json":
                src_file = (a.holds_from / bundle.name / name).resolve()
            else:
                src_file = src / name
            if src_file.exists() and not (target / name).exists():
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                os.link(src_file, target / name)
        s = run_contact_experiment(target, params=params, plot=False)
        print(bundle.name, s.get("status"), s.get("n_moves"), flush=True)


if __name__ == "__main__":
    main()
