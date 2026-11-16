"""정재영님 새 영상(sim_send) 결과를 시작.html 아래의 '새 영상' 페이지로 만든다. 순수 파이썬.

  python3 send_view.py <서버 결과 zip> <zip 안 out 폴더 이름> <페이지 이름> "<제목>" "<설정>" [날짜]
  그다음 python3 view_runs.py build 로 시작.html에 '새 영상 결과' 목록을 다시 쓴다(새영상/목록.json 기준).

zip 안 구조: <out 폴더>/<요청 파일 이름>/response.json (request.py --out 결과). 요청 파일은 저장소의
physim/shared/inputs/sim_send_1116/last_real/ (실제 다음 동작을 id "real" 후보로 더한 것)에서 읽어 meta(영상, 실제 순위, 정합 실패)를 붙인다.
페이지 = 문제(빨강 P2 / 파랑 P4)로 묶고, 파일마다: 실제 다음 동작(real)의 판정·부하, 후보 안 순위, 후보 10개 판정. 정합 실패 영상(meta.unreliable)은
'정합 실패, 믿지 않음' 표시, 7번째 자리(id 6) 이후의 발 air·wall 후보는 규칙으로 넣은 것이라 '규칙' 표시로 모델 후보와 구분한다."""
import html
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEW = Path(HERE.parent / "결과" / "결과보기")
OUT = VIEW / "새영상"
REQ = HERE.parent / "physim" / "shared" / "inputs" / "sim_send_1116" / "last_real"
KO = {"pass": "통과", "borderline": "경계", "dynamic": "동적", "fail": "실패"}
FEAS = ("pass", "borderline", "dynamic")
PROB = {"1102-01-P2": "빨강 (P2)", "1102-01-P4": "파랑 (P4)"}


def is_rule(c, meta):
    """A candidate the rules made (not the model): from the 7th place (id 6) on, with a foot in the air or on the wall."""
    if not isinstance(c["id"], int) or c["id"] < 6:
        return False
    return any(c["stance"].get(l, {}).get("type") in ("air", "wall") for l in ("lf", "rf"))


def chip(v, effort=None, extra=""):
    label = KO.get(v, "채점 안 함")
    e = f" {effort}" if effort is not None and v in FEAS else ""
    return f"<span class='chip {v or 'none'}'>{label}{e}</span>{extra}"


def read_file(req_path, resp):
    d = json.loads(req_path.read_text(encoding="utf-8"))
    meta, rows = d["meta"], {str(c["id"]): c for c in resp["candidates"]}
    real = rows.get("real")
    cands = []
    for c in d["candidates"]:
        if c["id"] == "real":
            continue
        r = rows.get(str(c["id"]), {})
        cands.append({"id": c["id"], "verdict": r.get("verdict"), "effort": r.get("effort"), "rule": is_rule(c, meta),
                      "moved": (next((m["moved"] for m in meta["candidates"] if m["id"] == c["id"]), None)) or [],
                      "why": r.get("why", "")})
    return {"file": req_path.stem, "wall": d["wall"], "meta": meta, "start": resp.get("current", {}),
            "real": {"verdict": (real or {}).get("verdict"), "effort": (real or {}).get("effort"), "why": (real or {}).get("why", "")},
            "rank": meta.get("real", {}).get("rank_in_candidates") if meta.get("real") else None, "cands": cands}


def page(title, settings, items, date):
    n_ok = lambda xs: sum(1 for x in xs if x["real"]["verdict"] in FEAS)
    good = [x for x in items if not x["meta"].get("unreliable")]
    by = {}
    for x in items:
        by.setdefault(x["wall"], []).append(x)
    head = (f"<p>실제 다음 동작 {len(good)}개(정합 실패 영상 제외): 가능(통과·경계·동적) {n_ok(good)}, 통과 "
            f"{sum(1 for x in good if x['real']['verdict'] == 'pass')}, 실패 {sum(1 for x in good if x['real']['verdict'] == 'fail')}, "
            f"채점 안 함 {sum(1 for x in good if not x['real']['verdict'])}. 영상이 끊긴 자세라 실제 동작이 없는 요청은 이 페이지에 없다.</p>")
    sections = []
    for wall, xs in by.items():
        trs = []
        for x in xs:
            m = x["meta"]
            bad = " <span class='chip bad'>정합 실패, 믿지 않음</span>" if m.get("unreliable") else ""
            rank = ("1위" if x["rank"] == 0 else f"{x['rank'] + 1}위") if x["rank"] is not None else "목록에 없음"
            start = "" if x["start"].get("solved", True) else " <span class='chip none'>시작 자세 못 풂</span>"
            cs = " ".join(chip(c["verdict"], c["effort"], extra=("<sup>규칙</sup>" if c["rule"] else "")) +
                          f"<small>{html.escape('+'.join(c['moved']))}</small>" for c in x["cands"])
            trs.append(f"<tr class='{'unrel' if m.get('unreliable') else ''}'><td>{html.escape(m['video_id'])} #{m['move_no']}{bad}{start}</td>"
                       f"<td>{html.escape('+'.join(m.get('real', {}).get('moved', [])))}</td>"
                       f"<td>{chip(x['real']['verdict'], x['real']['effort'])}<div class='w'>{html.escape(x['real']['why'][:80])}</div></td>"
                       f"<td>{rank}</td><td class='c'>{cs}</td></tr>")
        sections.append(f"<h2>{PROB.get(wall, wall)} · {len(xs)}개</h2><div class='wrap'><table>"
                        "<tr><th>영상 · 동작</th><th>실제로 움직인 팔다리</th><th>실제 다음 동작의 판정</th><th>후보 안 순위</th>"
                        "<th>후보 10개 판정 (<sup>규칙</sup> = 규칙으로 넣은 발 air·wall 후보)</th></tr>" + "".join(trs) + "</table></div>")
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:#faf9f5; --fg:#1f1e1c; --mute:#6b6862; --line:#e3e0d8; --card:#fff; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1c1b19; --fg:#ecebe6; --mute:#a19e96; --line:#3a3833; --card:#262522; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:28px 16px 48px; }} h1 {{ font-size:21px; margin:0 0 4px; }}
.sub {{ color:var(--mute); }} h2 {{ font-size:15px; margin:26px 0 8px; color:var(--mute); }} .wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; background:var(--card); border:1px solid var(--line); }}
th, td {{ padding:7px 9px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }} th {{ color:var(--mute); white-space:nowrap; }}
tr.unrel td {{ opacity:.55; }} td.c {{ min-width:420px; }} small {{ color:var(--mute); margin-right:6px; }} .w {{ color:var(--mute); font-size:12px; }}
.chip {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:12px; color:#fff; margin:1px 2px 1px 0; background:#8a93a3; }}
.chip.pass {{ background:#1fa046; }} .chip.borderline {{ background:#7d4fd0; }} .chip.dynamic {{ background:#d99200; }} .chip.fail {{ background:#d63a3a; }}
.chip.bad {{ background:#b42222; }} sup {{ color:var(--mute); font-size:10px; }}
</style></head><body><main>
<p><a href="../시작.html">← 시뮬2 결과 보기</a></p>
<h1>{html.escape(title)}</h1><p class="sub">{html.escape(settings)} · {html.escape(date)}</p>
{head}
{''.join(sections)}
<p class="sub">판정: 통과 ≤ 1.0, 경계 ≤ 1.15, 동적 ≤ 3.0, 그 위나 안 닿으면 실패. 순위는 재영님 모델의 확신도 순서(0이 1위, 힘 순서가 아님).
정합 실패 영상(v1bca68c2be5, 옆에서 찍어 벽과 맞지 않음)은 흐리게 표시하고 위 숫자에서 뺐다.</p>
</main></body></html>
"""


def add(zpath, inner, name, title, settings, date=""):
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        items = []
        for req in sorted(REQ.glob("*.json")):
            key = f"{inner}/{req.stem}/response.json"
            if key not in names:
                print("없음:", key)
                continue
            items.append(read_file(req, json.loads(z.read(key).decode("utf-8"))))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.html").write_text(page(title, settings, items, date), encoding="utf-8")
    reg = json.loads((OUT / "목록.json").read_text(encoding="utf-8")) if (OUT / "목록.json").exists() else []
    reg = [r for r in reg if r["name"] != name] + [{"name": name, "title": title, "settings": settings, "date": date, "n": len(items)}]
    (OUT / "목록.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(items), "파일 ->", OUT / f"{name}.html")


if __name__ == "__main__":
    if sys.argv[1] == "add":
        add(*sys.argv[2:7], *(sys.argv[7:8] or [""]))
    else:
        sys.exit(__doc__)
