"""Table of a run_view.py run: python make_table.py <out dir of run_view> [results/jaeyoung_run.md]
Reads <out>/manifest.js and <out>/raw/<id>/response.json (no viewer needed). feasible = pass / borderline / dynamic."""
import json
import sys
from collections import Counter
from pathlib import Path

FEAS = ("pass", "borderline", "dynamic")
KO = {"pass": "통과", "borderline": "경계", "dynamic": "동적", "fail": "실패"}


def main():
    out = Path(sys.argv[1])
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    t = (out / "manifest.js").read_text(encoding="utf-8")
    man = json.loads(t[t.index("=") + 1:].rstrip().rstrip(";"))
    rows = []
    for it in man["items"]:
        r = {}
        f = out / "raw" / it["id"] / "response.json"
        if f.exists():
            resp = json.loads(f.read_text(encoding="utf-8"))
            r = resp["candidates"][0]
            r["_start"] = resp.get("current", {})
        rows.append({**it, "v": r.get("verdict"), "code": r.get("code"), "why": r.get("why", ""), "effort": r.get("effort"),
                     "start": (r.get("_start") or {}).get("solved"), "start_why": (r.get("_start") or {}).get("why"),
                     "ran": bool(r), "notes": ""})

    def dist(items):
        c = Counter((x["v"] if x["v"] else ("채점 안 함" if x["ran"] else "미실행")) for x in items)
        return " · ".join(f"{KO.get(k, k)} {n}" for k, n in c.most_common())

    def rate(items):
        n = len(items)
        ok = sum(1 for x in items if x["v"] in FEAS)
        ps = sum(1 for x in items if x["v"] == "pass")
        return f"가능(통과·경계·동적) {ok}/{n} = {100 * ok / max(n, 1):.0f}% · 통과만 {ps}/{n} = {100 * ps / max(n, 1):.0f}%"

    real = [x for x in rows if x["group"] == "real" and x["id"].startswith("real_")]
    realg = [x for x in rows if x["group"] == "real" and x["id"].startswith("realg_")]
    cand = [x for x in rows if x["group"] == "cand"]
    free = [x for x in real if x.get("guess") or "air" in (x.get("label") or "")]
    lines = ["# 재영님 70개 (실제 12 + 후보 58), 벽 1102-01-P2 (빨강), 재영 체형 — 서버 실행 결과", ""]
    lines.append(f"① 실제 12개: {dist(real)} | {rate(real)}")
    lines.append(f"② 후보 {len(cand)}개: {dist(cand)}")
    agree = [x for x in cand if x["v"] and x.get("expected")]
    same = sum(1 for x in agree if x["expected"].startswith("pass") == (x["v"] in FEAS))
    cp_no = [x for x in agree if x["expected"].startswith("pass") and x["v"] not in FEAS]
    cn_yes = [x for x in agree if not x["expected"].startswith("pass") and x["v"] in FEAS]
    lines.append(f"③ 우리 판정 vs 재영님 coarse_pass: {same}/{len(agree)} 일치 (거름 통과인데 우리 불가 {len(cp_no)}, 걸러졌는데 우리 가능 {len(cn_yes)})")
    if realg:
        lines.append(f"(공중 발을 '벽 위 자리 추정'으로 바꿔 돌린 12개: {dist(realg)} | {rate(realg)})")
    lines += ["", "## 실제 동작 12개 (성공한 동작)", "| 번호 | 움직인 팔다리 | 판정 | 부하 | 이유 | 시작 자세 |", "|---|---|---|---|---|---|"]
    for x in real + realg:
        why = (x["why"] or "").replace("|", "/")[:60]
        lines.append(f"| {x['id']} | {x.get('moved') or '-'} | {KO.get(x['v'], x['v'] or ('채점 안 함' if x['ran'] else '미실행'))} | "
                     f"{x['effort'] if x['effort'] is not None else '-'} | {why or (x.get('start_why') or '')[:50]} | "
                     f"{'풀림' if x['start'] else ('못 풂' if x['start'] is False else '-')} |")
    if cn_yes or cp_no:
        lines += ["", "## 재영님 거름과 다른 후보"]
        for x in cp_no + cn_yes:
            lines.append(f"- {x['label']}: {x['expected']} / 우리 {KO.get(x['v'], x['v'])} {x['effort'] or ''} {(x['why'] or '')[:50]}")
    text = "\n".join(lines)
    print(text)
    if dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
