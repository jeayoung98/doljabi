"""정재영님 새 영상(sim_send_<묶음>) 결과 → 문제별 3D 보기 + 요약 페이지. 순수 파이썬.

  python3 send_3d.py <묶음 1116|1117|1117b> <풀어 둔 서버 결과 폴더> <만들 폴더> [요약 md]

묶음 이름 뒤 글자(1117b)는 같은 입력(sim_send_1117)을 다른 규칙으로 다시 돌린 결과(out_1117b_*). 후보에 stage(턱 규칙)가 있으면 칩 설명에 붙인다.

묶음 1117(11/17 수정본)은 out_1117_all / out_1117_last / out_1117_cut (전부 run_send.py, 3D 있음).
묶음 1116 결과 폴더 안: out_send_all/ (all_real 87개, physim/sim2_capsule/run_send.py 결과: <파일>/response.json, <파일>/data/<후보>.js,
scene_<wall>/wall.js·skin.js), out_send_cut/ (cut 2개, 같은 구조), out_send_last/ (last_real 10개, request.py --jobs 14 결과,
3D 없음). 아직 안 끝난 파일은 '대기 중'으로 둔다(다시 받아서 다시 돌리면 채워짐).
만드는 것: <폴더>/index.html (문제 → 영상 → 동작 표, 후보를 누르면 3D), <폴더>/P2·P4/ (viewall_template.html 뷰어, 영상별 묶음).
all/ 에 없는 영상(v689c5fe030d, vbbcad00e64c)은 out_send_last 결과를 3D 없이 같은 표에 넣는다.
정합 실패(meta.unreliable) 영상은 '믿지 않음'으로 표시하고 집계에서 뺀다. 7번째(id 6) 이후 발 air·wall 후보는 '규칙'."""
import collections
import html
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "physim" / "sim2_capsule"
INPUTS = HERE.parent / "physim" / "shared" / "inputs"
SET, REQ, OUTP = "1116", INPUTS / "sim_send_1116", "out_send"     # main() 이 묶음에 맞게 바꿈
SETTINGS = os.environ.get("SEND_SETTINGS", "3번 방식 (SIM2_HANDFIT=1 SIM2_WRISTFIX=1, 화면 손 보정 SIM2_VIEW_HOOK=1)")   # 다른 규칙으로 돌린 묶음은 이 변수로
KO = {"pass": "통과", "borderline": "경계", "dynamic": "동적", "fail": "실패"}
FEAS = ("pass", "borderline", "dynamic")
PROB = {"1102-01-P2": ("P2", "빨강 (P2)"), "1102-01-P4": ("P4", "파랑 (P4)")}
LIMB = {"lh": "왼손", "rh": "오른손", "lf": "왼발", "rf": "오른발"}


def is_rule(c):
    """7번째 자리(id 6)부터, 발이 air 또는 wall 인 후보 = 망이 아니라 규칙으로 넣은 것."""
    return isinstance(c["id"], int) and c["id"] >= 6 and any(c["stance"].get(l, {}).get("type") in ("air", "wall") for l in ("lf", "rf"))


def rows_of(raw):
    """요청 하나 = 한 줄. src: all / cut / last(all 에 없는 영상만)."""
    out = []
    srcs = [("all", "all_real", f"{OUTP}_all", True), ("cut", "cut", f"{OUTP}_cut", True), ("last", "last_real", f"{OUTP}_last", SET != "1116")]
    all_videos = {json.loads(f.read_text(encoding="utf-8"))["meta"]["video_id"] for f in (REQ / "all_real").glob("*.json")}
    for src, sub, od, has3d in srcs:
        for f in sorted((REQ / sub).glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            m = d["meta"]
            if src == "last" and m["video_id"] in all_videos:
                continue                                    # 이 동작은 all 에도 있다 (후보 목록만 조금 다름)
            rp = raw / od / f.stem / "response.json"
            resp = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
            done = resp is not None or (SET == "1116" and src == "last" and (raw / od).exists())   # 1116 last: 결과가 없으면 시작 자세에서 멈춘 것
            by = {str(r["id"]): r for r in (resp or {}).get("candidates", [])}
            cands = []
            for c in d["candidates"]:
                r = by.get(str(c["id"]), {})
                mv = next((x["moved"] for x in m["candidates"] if x["id"] == c["id"]), None) if c["id"] != "real" else (m.get("real") or {}).get("moved")
                cands.append({"id": str(c["id"]), "verdict": r.get("verdict"), "effort": r.get("effort"), "why": r.get("why", ""),
                              "rule": is_rule(c), "moved": mv or [], "stage": r.get("stage"), "has3d": has3d and (raw / od / f.stem / "data" / f"{c['id']}.js").exists()})
            start_why = (resp or {}).get("current", {}).get("why") if resp else ("현재 자세의 홀드를 쓸 수 없어 멈춤 (이 문제의 홀드가 아닌 곳을 디딤)" if done else "")
            out.append({"key": f.stem, "src": src, "wall": d["wall"], "meta": m, "done": done, "resp": resp, "start_why": start_why or "",
                        "rank": (m.get("real") or {}).get("rank_in_candidates"), "has_real": bool(m.get("real")), "cands": cands, "dir": raw / od / f.stem})
    out.sort(key=lambda x: (x["wall"], x["meta"]["video_id"], x["meta"]["move_no"], x["src"]))
    return out


def real_of(x):
    return next((c for c in x["cands"] if c["id"] == "real"), None)


def build_viewer(rows, raw, dst, wall):
    p, _ = PROB[wall]
    v = dst / p
    if v.exists():
        shutil.rmtree(v)
    (v / "data").mkdir(parents=True)
    scene = next((raw / od / f"scene_{wall}" for od in (f"{OUTP}_all", f"{OUTP}_cut", f"{OUTP}_last") if (raw / od / f"scene_{wall}" / "wall.js").exists()), None)
    if scene:
        for f in ("wall.js", "skin.js"):
            shutil.copy(scene / f, v / f)
    groups, items = {}, []
    for x in rows:
        if x["wall"] != wall or not any(c["has3d"] for c in x["cands"]) and x["src"] == "last":
            continue
        m = x["meta"]
        g = m["video_id"]
        groups[g] = f"{m['video_id']} · {m['file_name']}"
        for c in x["cands"]:
            iid = f"{x['key']}__{c['id']}"
            who = "실제 다음 동작" if c["id"] == "real" else f"후보 {c['id']}" + (" 규칙" if c["rule"] else "")
            lab = (f"#{m['move_no']} {who} · {'+'.join(LIMB.get(l, l) for l in c['moved']) or '그대로'}" + (" (cut)" if x["src"] == "cut" else "")
                   + (" (last)" if x["src"] == "last" else "") + (" (정합 실패, 믿지 않음)" if m.get("unreliable") else ""))
            it = {"id": iid, "group": g, "label": lab, "moved": "+".join(c["moved"])}
            if c["has3d"]:
                t = (x["dir"] / "data" / f"{c['id']}.js").read_text(encoding="utf-8")
                body = json.loads(t[t.index("]=") + 2:].rstrip().rstrip(";"))
                body["label"] = lab
                (v / "data" / f"{iid}.js").write_text(f"window.PV=window.PV||{{}};window.PV[{json.dumps(iid)}]=" +
                                                      json.dumps(body, ensure_ascii=False, separators=(",", ":")) + ";", encoding="utf-8")
                it.update(status="done", verdict=c["verdict"], effort=c["effort"], why=c["why"], ts=1)
            elif x["done"]:
                it.update(status="skipped", verdict=None, why=c["why"] or x["start_why"] or "채점하지 못함")
            else:
                it.update(status="pending")
            items.append(it)
    man = {"updated": 1, "targets": [], "items": items}
    (v / "manifest.js").write_text("window.PV_MANIFEST=" + json.dumps(man, ensure_ascii=False, separators=(",", ":")) + ";", encoding="utf-8")
    t = (SIM / "viewall_template.html").read_text(encoding="utf-8")
    t = re.sub(r"const GROUPS = \{.*?\};", "const GROUPS = " + json.dumps(groups, ensure_ascii=False) + ";", t, count=1)
    t = t.replace("<title>채점 시뮬 자세 보기</title>", f"<title>새 영상 {p} 자세 보기</title>").replace(
        "<h1>채점 시뮬 자세 보기</h1>", f"<h1><a href='../index.html'>←</a> 새 영상 {PROB[wall][1]}</h1>")
    t = t.replace("applyManifest(); if (!manifest.items.length)",
                  "applyManifest(); (function () { const id = decodeURIComponent(location.hash.slice(1)); const it = manifest.items.find(x => x.id === id);"
                  " if (it) { openState.add(it.group); renderList(); select(id); } })(); if (!manifest.items.length)")
    t = t.replace("setInterval(poll, 3000);", "")          # 결과는 고정 파일: 다시 읽지 않음
    # ?embed: 검수 페이지(review_page.html) 안의 iframe 으로 쓸 때. 목록을 숨기고, 부모가 보낸 {select: id} 로 항목만 바꿔 끼우며
    # (3D 라이브러리는 한 번만 로드), 재생(스페이스)·한 프레임(, .) 말고 키는 부모로 넘긴다.
    t = t.replace('fit(); view("back");',
                  'if (location.search.includes("embed")) { $("side").style.display = "none"; $("main").style.left = "0"; $("hint").style.display = "none";'
                  ' addEventListener("message", e => { if (e.data && e.data.select) select(e.data.select); });'
                  ' document.addEventListener("keydown", e => { if ([",", ".", " "].includes(e.key)) return; e.preventDefault(); e.stopImmediatePropagation();'
                  ' parent.postMessage({ key: e.key, code: e.code, ctrl: e.ctrlKey || e.metaKey }, "*"); }, true); }\n'
                  'fit(); view("back");', 1)
    (v / "index.html").write_text(t, encoding="utf-8")


def chip(c, link):
    v = c["verdict"]
    lab = KO.get(v, "채점 안 함") if v or c.get("_done") else "대기 중"
    e = f" {c['effort']}" if c["effort"] is not None and v in FEAS else ""
    cls = v or ("none" if c.get("_done") else "wait")
    tip = html.escape(f"{c['id']}: {'+'.join(c['moved'])} {'[' + c['stage'] + '] ' if c.get('stage') else ''}{c['why']}")
    s = f"<span class='chip {cls}' title='{tip}'>{lab}{e}</span>"
    return f"<a href='{link}'>{s}</a>" if link else s


def stats(rows):
    """문제별 숫자 (정합 실패·cut 제외, all 과 all 에 없는 영상의 last)."""
    S = {}
    for x in rows:
        if x["meta"].get("unreliable") or not x["has_real"]:
            continue
        s = S.setdefault(x["wall"], {"n": 0, "wait": 0, "real": collections.Counter(), "rank": collections.Counter(),
                                     "model": collections.Counter(), "rule": collections.Counter()})
        s["n"] += 1
        if not x["done"]:
            s["wait"] += 1
            continue
        r = real_of(x)
        s["real"][r["verdict"] or "none"] += 1
        s["rank"]["목록에 없음" if x["rank"] is None else f"{x['rank'] + 1}위"] += 1
        for c in x["cands"]:
            if c["id"] != "real":
                s["rule" if c["rule"] else "model"][c["verdict"] or "none"] += 1
    return S


def fmt(cn):
    return " · ".join(f"{KO.get(k, '채점 안 함')} {cn[k]}" for k in ("pass", "borderline", "dynamic", "fail", "none") if cn.get(k))


def rank_fmt(cn):
    key = lambda k: (k == "목록에 없음", int(k[:-1]) if k[:-1].isdigit() else 99)
    return " · ".join(f"{k} {cn[k]}" for k in sorted(cn, key=key))


def page(rows, S, date):
    secs = []
    for wall, (p, name) in PROB.items():
        xs = [x for x in rows if x["wall"] == wall]
        s = S.get(wall)
        feas = sum(s["real"][k] for k in FEAS) if s else 0
        wt = f", 대기 {s['wait']}" if s and s['wait'] else ""
        summ = (f"<p class='sum'>실제 다음 동작 {s['n']}개(정합 실패·cut 제외) 중 끝난 것 {s['n'] - s['wait']}: <b>가능 {feas}</b>"
                f" (통과 {s['real']['pass']} · 경계 {s['real']['borderline']} · 동적 {s['real']['dynamic']}), <b>불가 {s['real']['fail']}</b>,"
                f" 채점 안 함 {s['real']['none']}{wt}.<br>"
                f"실제 동작의 후보 안 순위: {rank_fmt(s['rank'])}<br>모델 후보 판정: {fmt(s['model'])}<br>규칙 후보(발 air·wall) 판정: {fmt(s['rule'])}</p>") if s else ""
        trs, last_vid = [], None
        for x in xs:
            m = x["meta"]
            if m["video_id"] != last_vid:
                last_vid = m["video_id"]
                all_bad = all(y["meta"].get("unreliable") for y in xs if y["meta"]["video_id"] == last_vid)
                trs.append(f"<tr class='vid'><td colspan='5'>{html.escape(m['video_id'])} · {html.escape(m['file_name'])}"
                           + (" <span class='chip bad'>정합 실패, 믿지 않음 (집계 제외)</span>" if all_bad else "") + "</td></tr>")
            for c in x["cands"]:
                c["_done"] = x["done"]
            link = lambda c: f"{p}/index.html#{x['key']}__{c['id']}" if c["has3d"] else None
            r = real_of(x)
            tags = {"cut": " <span class='chip none'>cut: 실제 동작 없음</span>", "last": " <span class='chip none'>last" + ("" if any(c["has3d"] for c in x["cands"]) else ", 3D 없음") + "</span>"}.get(x["src"], "")
            if m.get("unreliable"):
                tags += " <span class='chip bad'>정합 실패</span>"
            if m.get("off_list"):
                tags += f" <span class='chip none' title='{html.escape(json.dumps(m['off_list'], ensure_ascii=False))}'>목록 밖 홀드 → 벽</span>"
            if x["done"] and x["resp"] and not x["resp"].get("current", {}).get("solved", True) or (x["done"] and not x["resp"]):
                tags += f" <span class='chip none' title='{html.escape(x['start_why'])}'>시작 자세 못 풂</span>"
            rank = "-" if not x["has_real"] else ("목록에 없음" if x["rank"] is None else f"{x['rank'] + 1}위")
            cs = " ".join(chip(c, link(c)) + ("<sup>규칙</sup>" if c["rule"] else "") + f"<small>{c['id']}</small>" for c in x["cands"] if c["id"] != "real")
            trs.append(f"<tr class='{'unrel' if m.get('unreliable') else ''}'><td>#{m['move_no']}{tags}</td>"
                       f"<td>{html.escape('+'.join(LIMB.get(l, l) for l in (m.get('real') or {}).get('moved', [])) or '-')}</td>"
                       f"<td>{chip(r, link(r)) if r else '-'}<div class='w'>{html.escape((r or {}).get('why', '')[:70])}</div></td>"
                       f"<td>{rank}</td><td class='c'>{cs}</td></tr>")
        secs.append(f"<h2>{name} <a class='sub' href='{p}/index.html'>3D 목록 열기 →</a></h2>{summ}<div class='wrap'><table>"
                    "<tr><th>동작</th><th>실제로 움직인 팔다리</th><th>실제 다음 동작</th><th>후보 안 순위</th>"
                    "<th>후보 0~9 판정 (<sup>규칙</sup> = 규칙으로 넣은 발 air·wall 후보, 누르면 3D)</th></tr>" + "".join(trs) + "</table></div>")
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>새 영상 {SET} 결과</title>
<style>
:root {{ --bg:#faf9f5; --fg:#1f1e1c; --mute:#6b6862; --line:#e3e0d8; --card:#fff; --vid:#f0eee7; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1c1b19; --fg:#ecebe6; --mute:#a19e96; --line:#3a3833; --card:#262522; --vid:#2f2d29; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Malgun Gothic",sans-serif; }}
main {{ max-width:1200px; margin:0 auto; padding:28px 16px 48px; }} h1 {{ font-size:21px; margin:0 0 4px; }}
.sub {{ color:var(--mute); font-size:13px; font-weight:normal; }} h2 {{ font-size:17px; margin:30px 0 6px; }} .wrap {{ overflow-x:auto; }}
.sum {{ font-size:14px; }} a {{ color:inherit; }} a .chip {{ cursor:pointer; text-decoration:underline; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; background:var(--card); border:1px solid var(--line); }}
th, td {{ padding:6px 8px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }} th {{ color:var(--mute); white-space:nowrap; }}
tr.vid td {{ background:var(--vid); font-weight:600; }} tr.unrel td {{ opacity:.55; }} td.c {{ min-width:460px; }}
small {{ color:var(--mute); margin-right:5px; font-size:10px; }} .w {{ color:var(--mute); font-size:12px; }}
.chip {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:12px; color:#fff; margin:1px 1px 1px 0; background:#8a93a3; }}
.chip.pass {{ background:#1fa046; }} .chip.borderline {{ background:#7d4fd0; }} .chip.dynamic {{ background:#d99200; }} .chip.fail {{ background:#d63a3a; }}
.chip.wait {{ background:transparent; color:var(--mute); border:1px dashed var(--mute); }} .chip.bad {{ background:#b42222; }} sup {{ color:var(--mute); font-size:10px; }}
</style></head><body><main>
<h1>새 영상 요청 (sim_send_{SET}) 시뮬 결과</h1>
<p class="sub">2번 캡슐 시뮬, {html.escape(SETTINGS)}, --person jaeyoung --missing-hold skip · {html.escape(date)}</p>
{''.join(secs)}
<p class="sub">판정: 통과 ≤ 1.0, 경계 ≤ 1.15, 동적 ≤ 3.0, 그 위나 안 닿으면 실패. 가능 = 통과·경계·동적. 순위는 재영님 모델의 확신도 순서(1위 = id 0, 힘 순서 아님).
'시작 자세 못 풂' = 현재 자세를 풀지 못해 후보를 채점하지 않음(R21 처럼 이 문제의 홀드가 아닌 곳을 디딘 경우 포함). 점선 칩 = 아직 계산 중(대기 중).
all 에 없는 영상(v689c5fe030d, vbbcad00e64c)은 시도 마지막 동작(last) 요청만 있다. '목록 밖 홀드 → 벽' = 영상 속 사람이 문제 목록에 없는 홀드를 디뎌 재영님이 wall 접촉으로 적은 요청(meta.off_list).</p>
</main></body></html>
"""


def md(S, date):
    L = [f"# 새 영상 요청 (sim_send_{SET}) 시뮬 결과 — {date}", "",
         "2번 캡슐 시뮬 " + SETTINGS + ", `--person jaeyoung --missing-hold skip`. 요청: `shared/inputs/" + REQ.name + "/all_real`"
         "(all 87개 + 실제 다음 동작을 후보 `real`로) + all 에 없는 영상의 `last_real`. 정합 실패(meta.unreliable)·cut 제외. 서버 `~/capsule/" + OUTP + "_all`, `" + OUTP + "_last`.", "",
         "| 문제 | 요청 | 실제 다음 동작 가능 / 불가 / 채점 안 함 (통과·경계·동적) | 실제 동작의 후보 순위 | 모델 후보 판정 | 규칙 후보(발 air·wall) 판정 |",
         "|---|---|---|---|---|---|"]
    for wall, (p, name) in PROB.items():
        s = S.get(wall)
        if not s:
            continue
        feas = sum(s["real"][k] for k in FEAS)
        wt = f" (대기 {s['wait']})" if s['wait'] else ""
        L.append(f"| {name} | {s['n']}{wt} | {feas} / {s['real']['fail']} / {s['real']['none']} "
                 f"({s['real']['pass']}·{s['real']['borderline']}·{s['real']['dynamic']}) | {rank_fmt(s['rank'])} | {fmt(s['model'])} | {fmt(s['rule'])} |")
    return "\n".join(L) + "\n"


def main():
    global SET, REQ, OUTP
    SET, raw, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    REQ, OUTP = INPUTS / f"sim_send_{SET.rstrip('abcdefghijklmnopqrstuvwxyz')}", ("out_send" if SET == "1116" else f"out_{SET}")   # 1117b: 입력 1117, 결과 out_1117b_*
    date = __import__("datetime").date.today().isoformat()
    rows = rows_of(raw)
    dst.mkdir(parents=True, exist_ok=True)
    for wall in PROB:
        build_viewer(rows, raw, dst, wall)
    S = stats(rows)
    (dst / "index.html").write_text(page(rows, S, date), encoding="utf-8")
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(md(S, date), encoding="utf-8")
    print(md(S, date))
    print(f"끝난 요청 {sum(x['done'] for x in rows)}/{len(rows)} -> {dst / 'index.html'}")


if __name__ == "__main__":
    main()
