"""Error-range sweep: grade one prediction for many climbers drawn from coefficient ranges.

python sweep.py wall.xml pred.json --human human_range.json [-n 16] [--jobs 8] [--out out_sweep]

In the human file, a range is [lo, hi] in place of a number, e.g. "strength": [0.8, 1.2]. Climbers are drawn by
Latin hypercube (every range evenly covered), each one graded like score.py (no GIF). Writes sweep.json and
sweep.md: per move the share of climbers with each verdict, and for each ranged coefficient the values of the
climbers who made it (pass/borderline) vs. those who did not.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")                     # one core per climber; the pool gives the parallelism
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scipy.stats import qmc

OK = ("pass", "borderline")
ORDER = ("pass", "borderline", "dynamic", "fail")
KO = {"pass": "통과", "borderline": "경계", "dynamic": "동적", "fail": "실패"}


def draw(base: dict, n: int, seed: int = 0) -> list[dict]:
    """n climbers: every [lo, hi] in base replaced by a Latin-hypercube sample, the rest as given."""
    ranged = {k: v for k, v in base.items() if isinstance(v, list)}
    if not ranged:
        raise SystemExit("no [lo, hi] range in the human file - nothing to sweep (use score.py)")
    u = qmc.LatinHypercube(d=len(ranged), seed=seed).random(n)
    return [{**base, **{k: round(lo + (hi - lo) * u[i, j], 3) for j, (k, (lo, hi)) in enumerate(ranged.items())}}
            for i in range(n)]


def run_one(job):
    import score                                      # in the worker: score's module state is per climber
    wall, pred, human, overhang, floor_y, holds = job
    score.apply_human(human)
    rows, _ = score.grade(score.make_sim(Path(wall), overhang, floor_y, holds and Path(holds)), pred)
    return [{"move": r["move"], "limb": r["limb"], "hold": r["hold"], "verdict": r["verdict"],
             "t_reach": r.get("t_reach"), "why": r.get("why", "")} for r in rows]


def summarize(climbers: list[dict], results: list[list[dict]], ranges: dict) -> list[dict]:
    """Per move: verdict shares, and per ranged coefficient the mean of climbers who made it / didn't, with the
    gap as a fraction of the range (effect: + = more of it helps), largest effect first.
    ponytail: one coefficient at a time; a strength-to-mass style interaction shows only as two medium effects."""
    out = []
    for i, r0 in enumerate(results[0]):
        verdicts = [res[i]["verdict"] for res in results]
        row = {"move": r0["move"], "limb": r0["limb"], "hold": r0["hold"],
               "share": {v: verdicts.count(v) / len(verdicts) for v in ORDER if v in verdicts}, "split": {}}
        ok = [c for c, v in zip(climbers, verdicts) if v in OK]
        no = [c for c, v in zip(climbers, verdicts) if v not in OK]
        if ok and no:                                 # the verdict depends on the climber: show where it splits
            for k, (lo, hi) in ranges.items():
                m_ok, m_no = (sum(c[k] for c in g) / len(g) for g in (ok, no))
                row["split"][k] = {"ok": round(m_ok, 3), "no": round(m_no, 3), "effect": round((m_ok - m_no) / (hi - lo), 2)}
            row["split"] = dict(sorted(row["split"].items(), key=lambda kv: -abs(kv[1]["effect"])))
        out.append(row)
    return out


def report(summary, ranges: dict, n: int) -> str:
    rng = ", ".join(f"{k} {lo}~{hi}" for k, (lo, hi) in ranges.items())
    lines = [f"# 오차 범위 스윕 ({n}명, {rng})", "",
             "| 동작 | " + " | ".join(KO[v] for v in ORDER) + " | 판정 |", "|---|" + "---|" * (len(ORDER) + 1)]
    for r in summary:
        s = r["share"]
        top = max(s, key=s.get)
        verdict = f"확정: {KO[top]}" if s[top] == 1 else "클라이머에 따라 갈림"
        lines.append(f"| {r['move']} {r['limb']} → {r['hold']} | "
                     + " | ".join(f"{100 * s.get(v, 0):.0f}%" for v in ORDER) + f" | {verdict} |")
    for r in summary:
        if r["split"]:
            lines += ["", f"**{r['move']}번 ({r['limb']} → {r['hold']}) 해낸 사람 vs 못한 사람 평균** "
                          "(영향 = 평균 차이 ÷ 범위 폭, +면 클수록 유리, |0.3| 이상 굵게)"]
            for k, a in r["split"].items():
                eff = f"{a['effect']:+.2f}"
                lines.append(f"- {k}: {a['ok']} / {a['no']} → 영향 " + (f"**{eff}**" if abs(a["effect"]) >= 0.3 else eff))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", type=Path)
    ap.add_argument("pred", type=Path)
    ap.add_argument("--human", type=Path, required=True, help="human.json with [lo, hi] ranges")
    ap.add_argument("--holds", type=Path)
    ap.add_argument("-n", type=int, default=16, help="climbers to draw")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overhang", type=float, default=15.0)
    ap.add_argument("--floor-y", type=float)
    ap.add_argument("--out", type=Path, default=Path("out_sweep"))
    a = ap.parse_args()
    base = json.loads(a.human.read_text(encoding="utf-8"))
    ranges = {k: v for k, v in base.items() if isinstance(v, list)}
    climbers = draw(base, a.n, a.seed)
    pred = json.loads(a.pred.read_text(encoding="utf-8"))
    jobs = [(str(a.wall.resolve()), pred, c, a.overhang, a.floor_y, a.holds and str(a.holds.resolve()))
            for c in climbers]
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as pool:
        results = list(pool.map(run_one, jobs))
    summary = summarize(climbers, results, ranges)
    a.out.mkdir(exist_ok=True)
    (a.out / "sweep.json").write_text(json.dumps(
        {"ranges": ranges, "climbers": [{"human": {k: c[k] for k in ranges}, "moves": r}
                                        for c, r in zip(climbers, results)], "summary": summary},
        indent=1, ensure_ascii=False), encoding="utf-8")
    md = report(summary, ranges, a.n)
    (a.out / "sweep.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
