"""단계 계수 페이지에서 저장한 JSON -> 정리된 JSON + MD 보고서.
  python scripts/force_dir/layers_report.py <저장한 json> --out-json out/... --out-md out/..."""
import argparse, json

DIR = ["D", "DL", "L", "UL", "U", "UR", "R", "DR"]

def row(name, d): return f"| {name} | " + " | ".join(f"{d[k]:.2f}" for k in DIR) + " |"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("--out-json", required=True); ap.add_argument("--out-md", required=True); a = ap.parse_args()
    s = json.load(open(a.src, encoding="utf-8"))
    changed = {k: v for k, v in s["coef"].items() if v != s["coef_default"].get(k)}
    holds = []
    for h in s["holds"]:
        kinds = [u["kind"] for u in h["used_edges"]]
        holds.append(dict(id=h["id"], hold_type=h["hold_type"], reviewed=h["reviewed"], edited_by_human=h["edited_by_human"],
                          friction_edges=kinds.count("마찰면"), hook_edges=kinds.count("걸림면"), used_edges=h["used_edges"],
                          size=h["size"], quality=dict(pull=h["quality"][0], push=h["quality"][1]),
                          pull8=h["pull8"], push8=h["push8"], pull8_gravity=h["pull8_gravity"], push8_gravity=h["push8_gravity"],
                          why=h.get("suggest_why", ""), memo=h.get("memo", "")))
    out = dict(problem=s["problem"], image=s["image"], source=s["source"], excluded=s["excluded"], method=s["method"], saved_at=s["saved_at"],
               angle=s["angle"], formula=s["formula"], coef=s["coef"], coef_changed_from_default=changed, holds=holds)
    json.dump(out, open(a.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    L = [f"# {s['problem']} 외곽선 힘방향 (단계 계수) 정리", "",
         f"- 사진 `{s['image']}`, 라벨 `{s['source']}`, 제외 홀드 {s['excluded'] or '없음'}, 저장 {s['saved_at'][:16].replace('T', ' ')}",
         f"- 검수 완료 {sum(h['reviewed'] for h in holds)} / {len(holds)} 홀드, 사람이 고친 홀드 {sum(h['edited_by_human'] for h in holds)}개",
         f"- 방향 = 손·발이 홀드에 거는 힘(화면 기준, D=아래). 값은 0~1.", f"- 식: {s['formula']}", "",
         "## 계수", "", "| 유형 | pull 품질 | push 품질 | pull β | push β |", "|---|---|---|---|---|"]
    for t, (qp, qs) in s["coef"]["quality"].items():
        bp, bs = s["coef"]["beta"][t]; L.append(f"| {t} | {qp} | {qs} | ±{bp}° | ±{bs}° |")
    c = s["coef"]
    L += ["", f"- ② 면 역할: 쓰는 부분 {c['role']['used']}, 몸통 {c['role']['body']}, 표시 없음 {c['role']['unknown']}",
          f"- ⑥ 걸림면 pull 품질: {c['hook']['pull']} (유형 값보다 낮으면 유형 값)", f"- ④ 크기: min(1, √(넓이 ÷ {c['size_ref']}))",
          "- ⑤ 중력: " + ", ".join(f"{d} {v}" for d, v in zip(DIR, c["gravity"]["pull"])) + " (pull) / " + ", ".join(f"{d} {v}" for d, v in zip(DIR, c["gravity"]["push"])) + " (push)",
          "- 기본값에서 바꾼 계수: " + (", ".join(changed) if changed else "없음"), "",
          "## 홀드 요약 (홀드 능력, 중력 없음)", "", "| 홀드 | 유형 | 쓰는 부분 | pull 최대 | push 최대 | 검수 |", "|---|---|---|---|---|---|"]
    best = lambda d: max(d, key=d.get)
    for h in holds:
        parts = f"마찰 {h['friction_edges']} · 걸림 {h['hook_edges']}" if h["used_edges"] else "표시 없음"
        L.append(f"| {h['id']} | {h['hold_type']} | {parts} | {best(h['pull8'])} {h['pull8'][best(h['pull8'])]:.2f} | {best(h['push8'])} {h['push8'][best(h['push8'])]:.2f} | "
                 f"{'완료' if h['reviewed'] else '-'}{' (고침)' if h['edited_by_human'] else ''} |")
    L += ["", "## 홀드별 8방향", ""]
    for h in holds:
        L += [f"### {h['id']}번 · {h['hold_type']}", "",
              f"- 쓰는 부분: 마찰면 변 {h['friction_edges']}개, 걸림면 변 {h['hook_edges']}개 / ③ 품질 pull {h['quality']['pull']} · push {h['quality']['push']} / ④ 크기 {h['size']}",
              f"- 검수: {'완료' if h['reviewed'] else '안 함'}{', 사람이 고침' if h['edited_by_human'] else ', 1차 판단 그대로'}"]
        if h["why"]: L.append(f"- 1차 판단 근거: {h['why']}")
        if h["memo"]: L.append(f"- 메모: {h['memo']}")
        L += ["", "| | " + " | ".join(DIR) + " |", "|---|" + "---|" * 8,
              row("pull 능력", h["pull8"]), row("push 능력", h["push8"]), row("pull × 중력", h["pull8_gravity"]), row("push × 중력", h["push8_gravity"]), ""]
    open(a.out_md, "w", encoding="utf-8").write("\n".join(L))
    print("wrote", a.out_json, a.out_md)

if __name__ == "__main__":
    main()
