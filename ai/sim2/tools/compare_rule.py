"""새 규칙(턱 -> 까치발 -> 홀드 윗면 -> 실패) 보기 폴더를 옛 보기와 한 장으로 비교하는 html을 만든다.
  python compare_rule.py <옛 보기 폴더> <새 보기 폴더> <만들 html> [옛 이름] [새 이름]
표: 실제 동작(성공한 동작이라 가능이어야 함)과 확실한 실패(실패여야 함)가 옛/새 규칙에서 어떻게 나왔나 + 새 규칙의 단계·이유.
순수 파이썬."""
import html
import json
import os
import sys
from pathlib import Path

OLD, NEW, OUT = (Path(a) for a in sys.argv[1:4])
ON, NN = (sys.argv[4] if len(sys.argv) > 4 else OLD.name), (sys.argv[5] if len(sys.argv) > 5 else NEW.name)
KO = {"pass": "통과", "borderline": "경계", "dynamic": "동적", "fail": "실패", None: "채점 안 함"}
FEAS = {"pass", "borderline", "dynamic"}


def manifest(d):
    t = (d / "manifest.js").read_text(encoding="utf-8")
    return {i["id"]: i for i in json.loads(t[t.index("{"):t.rindex("}") + 1])["items"]}


def raw(d, id_):
    try:
        r = json.loads((d / "raw" / id_ / "response.json").read_text(encoding="utf-8"))
        return r["current"], r["candidates"][0]
    except Exception:
        return {}, {}


old, new = manifest(OLD), manifest(NEW)
rows, ok, dist, left = [], {"real": [0, 0], "realg": [0, 0], "sure": [0, 0]}, {}, 0
for id_, n in new.items():
    if n.get("status") != "done" and not (n.get("verdict") or n.get("why")):
        left += 1                                  # not finished yet (partial run)
        continue
    o = old.get(id_, {})
    g = n["group"]
    cur, c = raw(NEW, id_)
    want = None if g == "cand" else g != "sure"    # real / realg: feasible, sure: fail, cand: no truth
    def good(v, has):
        return None if want is None or not has else (v in FEAS) == want
    gn, go = good(n.get("verdict"), True), good(o.get("verdict"), bool(o and o.get("status") == "done"))
    if g in ok:
        ok[g][0] += bool(gn)
        ok[g][1] += 1
    d = dist.setdefault(g, {})
    key = (KO[o.get("verdict")] if o else "-", KO[n.get("verdict")])
    d[key] = d.get(key, 0) + 1
    stage = c.get("stage") or cur.get("stage") or ""
    why = (c.get("why") or n.get("why") or cur.get("why") or "")
    mark = lambda x: "" if x is None else ("<b class=g>맞음</b>" if x else "<b class=b>틀림</b>")
    rows.append(f"<tr class='{g}'><td>{html.escape(id_)}</td><td>{html.escape(n.get('label') or '')}</td>"
                f"<td>{KO[o.get('verdict')]} {mark(go)}</td><td>{KO[n.get('verdict')]} {mark(gn)}</td>"
                f"<td>{html.escape(stage)}</td><td class=w>{html.escape(why[:160])}</td></tr>")
summ = "".join(f"<tr><td>{g}</td><td>{ok[g][0]}/{ok[g][1]}</td></tr>" for g in ok if ok[g][1])
change = "".join(f"<tr><td>{g}</td><td>{html.escape(a)} → {html.escape(b)}</td><td>{n}</td></tr>"
                 for g, d in dist.items() for (a, b), n in sorted(d.items(), key=lambda kv: -kv[1]))
links = " · ".join(f'{t}: <a href="{os.path.relpath(d / "index.html", OUT.parent).replace(os.sep, "/")}">{html.escape(nm)}</a>'
                   for t, d, nm in (("옛 보기", OLD, ON), ("새 보기", NEW, NN)) if (d / "index.html").exists())
page = f"""<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>새 규칙 비교</title><style>
body{{font:15px/1.55 system-ui,"Malgun Gothic",sans-serif;margin:0;background:#faf9f5;color:#1f1e1c}}main{{max-width:1100px;margin:0 auto;padding:24px 16px 48px}}
@media(prefers-color-scheme:dark){{body{{background:#1c1b19;color:#ecebe6}}td,th{{border-color:#3a3833!important}}a{{color:#e07a5f}}}}
h1{{font-size:21px;margin:0 0 6px}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:6px 8px;border-bottom:1px solid #e3e0d8;text-align:left;vertical-align:top}}
th{{color:#888;white-space:nowrap}}.w{{font-size:13px;color:#888}}.g{{color:#2a8a3e}}.b{{color:#c8553d}}tr.sure td{{background:rgba(200,85,61,.06)}}
.box{{border:1px solid #e3e0d8;border-radius:8px;padding:10px 14px;margin:12px 0}}</style><main>
<h1>새 규칙 비교: 옛 보기 vs 새 보기</h1>
<div class=box><b>새 규칙</b>: 손은 무조건 돌의 턱(잡을 수 있는 곳)으로 간다. 안 닿으면 ① 까치발(발목 60도, 발가락 끝 끝으로 서기)
② 발이 선 돌의 맨 윗면 순서로 풀어 본다. 그래도 안 닿으면 실패. 시작 자세는 턱만으로 못 버티면 그 돌의 면도 누르게 한다.<br>
<b>보는 법</b>: 실제 동작은 정재영이 영상에서 성공한 동작이라 <b>가능(통과·경계·동적)</b>이어야 맞고, 확실한 실패는 <b>실패</b>여야 맞다.
같은 번호를 두 보기에서 열어 손이 턱에 가는지 눈으로 본다 (보기 안 왼쪽 목록에서 같은 번호 선택).</div>
<p>{links}</p>
<p>미완료 {left}개는 뺐음. 그룹: real 실제 동작 12, realg 공중 발 추정, sure 확실한 실패, cand 재영 후보(정답 없음).</p>
<table style="width:auto"><tr><th>그룹</th><th>새 규칙이 맞음</th></tr>{summ}</table>
<h3>옛 규칙 → 새 규칙 판정이 바뀐 개수</h3><table style="width:auto"><tr><th>그룹</th><th>옛 → 새</th><th>개수</th></tr>{change}</table>
<table><tr><th>번호</th><th>동작</th><th>옛 규칙</th><th>새 규칙</th><th>단계</th><th>이유</th></tr>
{''.join(rows)}</table></main></html>"""
OUT.write_text(page, encoding="utf-8")
print("written", OUT, len(rows), "rows", ok)
