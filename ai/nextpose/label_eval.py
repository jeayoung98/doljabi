"""Score the judge against human possible/impossible labels from label_sheet.py.
usage: label_eval.py <analysis_dir> <problem> [--filled labels_filled.csv]
model verdicts compared: (a) end >= 1 only, (b) end >= 1 and during >= 1 (the grade). Prints confusion, precision, recall, specificity."""
import sys, os, csv, argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("problem"); ap.add_argument("--filled"); a = ap.parse_args()
    d = os.path.join(a.analysis_dir, "stance", a.problem, "plan", "label"); lab = {r["no"]: r for r in csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8-sig"))}
    raw = {r["no"]: r["answer"] for r in csv.DictReader(open(a.filled or os.path.join(d, "labels_filled.csv"), encoding="utf-8-sig"))}
    ans = {n: v[0] for n, v in raw.items()}   # v2 sheet: nj (관절) / nf (힘) both count as 불가
    ctrl = [(lab[n], raw[n]) for n in ans if n in lab and lab[n].get("control") == "1"]   # real stances mixed in blind: not scored, reported
    if ctrl: print("controls (real stances, blind):", ", ".join(f"#{r['no']} {r['move']} → {v}" for r, v in ctrl), f"| real judged 가능 {sum(v == 'y' for _, v in ctrl)}/{len(ctrl)}")
    rows = [(lab[n], v) for n, v in ans.items() if v in ("y", "n") and n in lab and lab[n].get("control") != "1"]
    print(f"labelled {len(raw)} | usable (가능/불가) {len(rows)} | human 가능 {sum(v == 'y' for _, v in rows)} 불가 {sum(v == 'n' for _, v in rows)}"
          + (f" (관절 {sum(v == 'nj' for v in raw.values())}, 힘 {sum(v == 'nf' for v in raw.values())})" if any(v in ('nj', 'nf') for v in raw.values()) else ""))
    for name, pred in (("end>=1", lambda r: float(r["model_end"]) >= 1), ("end>=1 & during>=1 (grade ok)", lambda r: r["model_grade"] in ("safe", "marginal"))):
        tp = sum(pred(r) and v == "y" for r, v in rows); fp = sum(pred(r) and v == "n" for r, v in rows); fn = sum((not pred(r)) and v == "y" for r, v in rows); tn = sum((not pred(r)) and v == "n" for r, v in rows)
        f = lambda x, y: f"{x / y:.2f}" if y else "n/a"
        print(f"[{name}] TP {tp} FP {fp} FN {fn} TN {tn} | precision {f(tp, tp + fp)} recall {f(tp, tp + fn)} specificity {f(tn, tn + fp)} | model says ok {tp + fp}/{len(rows)}, human says ok {tp + fn}/{len(rows)}")
    fps = [r for r, v in rows if float(r["model_end"]) >= 1 and v == "n"]
    if fps: print("false positives (model ok, human 불가):"); [print("  #" + r["no"], r["move"], "end", r["model_end"], "during", r["model_during"]) for r in fps]
    fns = [r for r, v in rows if float(r["model_end"]) < 1 and v == "y"]
    if fns: print("false negatives (model not ok, human 가능):"); [print("  #" + r["no"], r["move"], "end", r["model_end"], "during", r["model_during"]) for r in fns]


if __name__ == "__main__": main()
