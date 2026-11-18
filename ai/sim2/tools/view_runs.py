"""결과보기 폴더 관리: 서버 결과 zip 하나를 번호 붙은 보기 폴더로 넣고, 시작.html(발전 기록 표 + 링크)을 다시 만든다.

  python3 view_runs.py add <zip> <out 폴더 이름(zip 안)> <보기 이름> "<제목>" "<설정>" "<메모>"
  python3 view_runs.py build            # runs.json 기준으로 숫자만 다시 계산하고 시작.html 다시 쓰기

보기 폴더 = 템플릿(index.html, wall.js, skin.js) + zip 안의 manifest.js, data/*.js.
숫자(실제 12개 통과·가능·채점 안 함, 후보·확실한 실패·합성, 손이 돌 속에 든 깊이)는 매번 파일에서 다시 센다.
순수 파이썬(numpy 없음). 손 깊이: 마지막 프레임의 두 손(화면 손 막대의 중심선 9점)이 잡은 홀드 메시 안에 얼마나 들었나.
"""
import html, json, math, shutil, sys, zipfile
from pathlib import Path

import os
# 결과보기 폴더: 저장소(ai/sim2/결과/결과보기)가 기본. 다른 곳이면 SIM2_VIEW_DIR 로.
VIEW = Path(os.environ.get("SIM2_VIEW_DIR") or Path(__file__).resolve().parent.parent / "결과" / "결과보기")
REG = VIEW / "runs.json"
TEMPLATE = "3_손목수정"
KO = {"pass": "통과", "borderline": "경계", "dynamic": "동적", "fail": "실패"}
FEAS = ("pass", "borderline", "dynamic")


def load_js(p, after="="):
    t = p.read_text(encoding="utf-8")
    return json.loads(t[t.index(after) + len(after):].rstrip().rstrip(";"))


def manifest(d):
    return load_js(d / "manifest.js")


def fix_running(d):
    """A killed duplicate run leaves items 'running' although their data file is there: take the data file's verdict."""
    m, n = manifest(d), 0
    for it in m["items"]:
        f = d / "data" / f"{it['id']}.js"
        if it.get("status") == "running" and f.exists():
            x = load_js(f, "]=")
            it.update(status="done", verdict=x.get("verdict"), code=x.get("code"), effort=x.get("effort"), why=x.get("why"))
            n += 1
    if n:
        (d / "manifest.js").write_text("window.PV_MANIFEST=" + json.dumps(m, ensure_ascii=False) + ";", encoding="utf-8")
    return n


# ---- hand-in-stone depth (pure Python ray casting against the hold's visual mesh) ----
sub = lambda a, b: [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
add = lambda a, b: [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
mul = lambda a, s: [a[0] * s, a[1] * s, a[2] * s]
dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    n = math.sqrt(dot(a, a)) + 1e-12
    return mul(a, 1 / n)


def qrot(q, v):                                       # q = w, x, y, z
    w, u = q[0], q[1:4]
    t = mul(cross(u, v), 2)
    return add(add(v, mul(t, w)), cross(u, t))


DIRS = [unit(d) for d in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 1, 1], [1, -1, 1],
                          [-1, 1, 1], [-1, -1, 1], [1, 1, -1], [1, -1, -1], [-1, 1, -1], [-1, -1, -1])]
_TRI = {}


def hold_tris(wall, num):
    if num not in _TRI:
        g = next((g for g in wall["geoms"] if g["name"] == f"hvis_{num}"), None)
        if g is None:
            _TRI[num] = None
        else:
            m, p = wall["meshes"][g["mesh"]], g["pose"]
            v = m["vert"]
            P = [add(qrot(p[3:7], v[i:i + 3]), p[:3]) for i in range(0, len(v), 3)]
            f = m["face"]
            _TRI[num] = [(P[f[i]], sub(P[f[i + 1]], P[f[i]]), sub(P[f[i + 2]], P[f[i]])) for i in range(0, len(f), 3)]
    return _TRI[num]


def ray_hits(o, d, tris):
    out = []
    for a, e1, e2 in tris:
        h = cross(d, e2)
        det = dot(e1, h)
        if abs(det) < 1e-12:
            continue
        s = sub(o, a)
        u = dot(s, h) / det
        if u < 0 or u > 1:
            continue
        q = cross(s, e1)
        v = dot(d, q) / det
        if v < 0 or u + v > 1:
            continue
        t = dot(e2, q) / det
        if t > 1e-9:
            out.append(t)
    return out


def depth_in(p, tris):
    """How deep p is inside the mesh (nearest surface hit, m), 0 when outside (majority of 14 rays)."""
    inside, near = 0, 9.0
    for d in DIRS:
        h = ray_hits(p, d, tris)
        inside += len(h) % 2
        near = min([near] + h)
    return near if inside > len(DIRS) / 2 else 0.0


def hand_depths(d, wall):
    """Per real move (last frame), per hand: deepest point of the hand's centre line inside the hold it is on, m."""
    res = []
    for f in sorted((d / "data").glob("real*.js")):
        x = load_js(f, "]=")
        if not x.get("frames"):
            continue
        fr = x["frames"][-1]
        for h, gi, wi in (("L", 10, 9), ("R", 16, 15)):
            hold = (fr.get("contacts") or {}).get(h + "H")
            tris = hold_tris(wall, hold) if hold else None
            if not tris:
                continue
            g = fr["g"]
            c, wr = g[7 * gi:7 * gi + 3], g[7 * wi:7 * wi + 3]
            tip = add(c, sub(c, wr))
            worst = max(depth_in(add(wr, mul(sub(tip, wr), k / 8)), tris) for k in range(9))
            res.append((x["id"], h, hold, worst))
    return res


def stats(d, wall):
    m = manifest(d)
    by = {}
    for it in m["items"]:
        by.setdefault(it["group"], []).append(it)
    s = {}
    real = [it for it in by.get("real", []) if it["id"].startswith("real_")]
    if real:
        v = [it.get("verdict") if it.get("status") == "done" else None for it in real]
        s["real"] = {"n": len(real), "pass": sum(x == "pass" for x in v), "feas": sum(x in FEAS for x in v),
                     "none": sum(x is None for x in v)}
        hd = hand_depths(d, wall)
        if hd:
            s["hand"] = {"n": len(hd), "in1": sum(w > 0.01 for *_, w in hd), "max": round(100 * max(w for *_, w in hd), 1),
                         "mean": round(100 * sum(w for *_, w in hd) / len(hd), 1)}
    for g in ("cand", "sure", "synth"):
        if by.get(g):
            c = {}
            for it in by[g]:
                k = KO.get(it.get("verdict"), "채점 안 함") if it.get("status") == "done" else "채점 안 함"
                c[k] = c.get(k, 0) + 1
            s[g] = c
    if by.get("sure"):
        s["sure_ok"] = sum(it.get("status") == "done" and it.get("verdict") not in FEAS for it in by["sure"])
        s["sure_n"] = len(by["sure"])
    if by.get("cand"):
        s["cand_lenient"] = sum(it.get("verdict") == "pass" and not str(it.get("expected", "")).startswith("pass") for it in by["cand"])
    return s


EXTRA_LINKS = [("새영상/1117/index.html",   # 결과보기 폴더 기준 경로
                "새 영상 요청 1117 (재영님 수정본) — 빨강 P2·파랑 P4, 판정 누르면 3D",
                "SIM2_HANDFIT=1 SIM2_WRISTFIX=1 SIM2_VIEW_HOOK=1 · --person jaeyoung --missing-hold skip (3번 방식) · 172 cm만",
                "실제 다음 동작 가능/불가/시작 자세 못 풂 — 빨강 18/3/4, 파랑 19/10/20. 요약 physim/sim2_capsule/results/sim_send_1117.md. "
                "1116(목록 밖 홀드 R21·H133으로 멈춤)을 대체."),
               ("새영상/루트_1117/index.html",
                "재영님 루트 3개 (스타트 → 탑) — 이어지는 GIF + 단계별 판정",
                "3번 방식 (SIM2_HANDFIT=1 SIM2_WRISTFIX=1 SIM2_VIEW_HOOK=1) · 172 cm · 서버 out_route_1117",
                "가능 단계/전체: 루트1(파랑 P4) 1/17, 루트2(파랑 P4) 1/16, 루트3(빨강 P2) 4/13. 시작 자세 3개 모두 못 풂. "
                "실패 단계는 IK 로 이어 붙임(보간, 물리 아님).")]

RULE16 = """<h2>16. 새 규칙 (턱 → 까치발 → 홀드 윗면 → 실패) <span class='date'>11/17 · 최신</span></h2>
<div class='card' style='display:block;margin:0 0 8px'><div class='s'>SIM2_JAW_RULE=1 · SIM2_HANDFIT=1 · SIM2_WRISTFIX=1 · SIM2_HAND_FLAT=1 · SIM2_VOLUME_ALL=1 (발 240, 손바닥 중심 규칙은 끔)</div>
<div class='d'>손은 항상 돌의 턱 위치로 가고, 돌의 면은 힘만 보탠다. 안 닿으면 까치발(발목 60°, 발가락 끝) → 발이 선 돌 윗면 순서로 풀어 보고, 그래도 안 되면 실패.
까치발·윗면으로 닿아도 동적 동작이 필요한 한계 자세는 실패로 둔다. 시작 자세도 같은 단계로 푼다. 규칙 설명: physim/shared/09_턱_규칙.md</div></div>
<a class='card' href='19_동적한계는실패/index.html'><div class='t'>19. 동적 한계는 실패 <span class='date'>11/17</span></div><div class='s'>최종 규칙 · 두 개만 확인 (sure_1, 실제 2번)</div><div class='d'>까치발로 닿지만 동적이 필요한 한계 자세는 실패로 둠: 확실한 실패 sure_1 동적 → 실패, 실제 2번은 그대로 동적.</div></a>
<a class='card' href='18_면은힘만_눈으로비교/index.html'><div class='t'>18. 손은 턱, 면은 힘만 <span class='date'>11/17</span></div><div class='s'>실제 10개(4·8번은 17번) + 확실한 실패 10개</div><div class='d'>실제 10개 중 가능 9 (옛 14번과 같은 수; 5번은 옛 규칙도 시작 자세를 못 풂), 확실한 실패 10개 중 실패 9 (sure_1 동적).</div></a>
<a class='card' href='17_새규칙_고침_눈으로비교/index.html'><div class='t'>17. 새 규칙 고침 1 (실제 4·8번) <span class='date'>11/17</span></div><div class='s'>손바닥 중심 규칙 끔 · 시작 자세는 손이 면도 누름</div><div class='d'>실제 4번: 시작 자세 못 풂 → 통과, 실제 8번: 시작 자세 못 풂 → 동적(가능).</div></a>
<a class='card' href='16_새규칙_눈으로비교/index.html'><div class='t'>16. 이전 새 규칙 (실제 12 + 확실한 실패 10) <span class='date'>11/17</span></div><div class='s'>손바닥 중심을 턱 선에 놓기 + 손은 턱만 잡기 (처음 만든 버전)</div><div class='d'>실제 동작 가능 9/12 (옛 14번 11/12), 확실한 실패 10/10. 몸 부하가 커져 성공한 동작 3·4·8번이 실패·시작 못 풂으로 나와 고침.</div></a>
<div class='card' style='display:block;margin:0 0 8px'><div class='t'>비교 페이지</div><div class='d'>
<a href='비교_이전규칙_vs_새규칙_일부.html'>이전 새 규칙 vs 옛 규칙 (서버 일부 57개)</a> ·
<a href='비교_새규칙.html'>16번 비교 (실제 12 + 확실한 실패 10)</a> ·
<a href='비교_고친규칙_4번_8번.html'>고친 규칙 실제 4·8번</a> ·
<a href='비교_1단계_실제10개.html'>1단계 실제 10개</a> ·
<a href='비교_1·2단계_실제와확실한실패.html'>1·2단계 실제 + 확실한 실패</a></div></div>
<div class='card' style='display:block;margin:0 0 16px'><div class='t'>서버 검증 결과 (rule3, 11/17 · 다른 세션이 보고한 값)</div><div class='d'>
1단계 실제 10개: 9/10 · 2단계 확실한 실패 10개: 10/10 (서버 out_rule3_s12) · 3단계 새 영상 실제 10개: 가능 8 · 불가 0 · 못 풂 2 · 4단계 20개: 가능 9 · 불가 5 · 못 풂 6 ·
5단계 last 10: 통과 4 · 동적 1 · 불가 1 · 못 풂 4 · 6단계 후보 66개: 가능 45 (깨끗한 것 37/49 = 76%, 순위 1·2·3위 64·94·67%).<br>
데이터 확인: 요청 매핑 오류(손이 H032에 붙음, 볼륨 위 발이 벽 위치) 13개 · 손만 고친 fix34h 9개 → 가능 6 · 고친 뒤 실제 30: 23/28 = 82%, 깨끗한 것 18/21 = 86%.<br>
<b>rule4</b>(문제 밖 볼륨 발 허용, SIM2_VOLUME_FOOT, 3f2108a) 3·4단계 최종 30개(고친 데이터): <b>가능 27/30 = 90%</b> (통과 8 · 경계 6 · 동적 13 · 실패 3, 못 풂 0, 볼륨 딛기 8, 시작 자세 전부 풀림). 실패 3: v05c10d71d82_m007(균형), m010(턱 39.6 cm), ve28c18a4315_m005(R_ankle_inv). rule4 1·2단계(서버 out_rule4_s12): 실제 <b>9/10</b>, 확실한 실패 <b>10/10</b> — rule3와 판정 동일, 볼륨 딛기 0회.<br>엄격 볼륨 기준(SIM2_VOLUME_FOOT=strict)으로 바꾸면: 볼륨을 딛는 8개 중 7개(R21·H1002)는 그대로이고, v2a274d7f3eb_m001(P2, 오른발 H133 — 작은 일반 홀드)만 허용에서 빠져 채점 안 됨이 된다 → 26/29 (이 PC에서 같은 코드 경로라는 점으로 계산한 값, 서버에서 다시 돌리지는 않음).<br>
근거 문서: <a href='검증문서/검증_요약_1117.html'>검증 요약 1117</a> · <a href='검증문서/판정표_3·4단계.html'>판정표 3·4단계</a> · <a href='검증문서/볼륨_매핑_스캔.html'>볼륨 매핑 스캔</a> ·
<a href='검증문서/볼륨발허용_목록.html'>볼륨 발 허용 목록(넓게 29 / 엄격 8)</a></div></div>
"""


def page(runs):
    rows, cards = [], []
    send_cards = ""                                   # 새 영상(sim_send) 결과 페이지들: 새영상/목록.json (tools/send_view.py)
    lst = VIEW / "새영상" / "목록.json"
    if lst.exists():
        items = json.loads(lst.read_text(encoding="utf-8"))
        send_cards = "<h2>새 영상 결과 (정재영님 sim_send)</h2>" + "".join(
            f"<a class='card' href='새영상/{html.escape(i['name'])}.html'><div class='t'>{html.escape(i['title'])} "
            f"<span class='date'>{html.escape(i.get('date', ''))}</span></div><div class='s'>{html.escape(i.get('settings', ''))}</div>"
            f"<div class='d'>파일 {i.get('n', 0)}개 · 문제별(빨강·파랑) · 실제 다음 동작과 후보 10개 판정</div></a>" for i in items)
    for path, title, sett, note in EXTRA_LINKS:
        send_cards = send_cards or "<h2>새 영상 결과 (정재영님 sim_send)</h2>"
        href = path
        send_cards += (f"<a class='card' href='{html.escape(href)}'><div class='t'>{html.escape(title)}</div>"
                       f"<div class='s'>{html.escape(sett)}</div><div class='d'>{html.escape(note)}</div></a>")
    for r in runs:
        s = r.get("stats", {})
        re_, hd = s.get("real"), s.get("hand")
        real = f"{re_['pass']} / {re_['feas']} / {re_['none']}" if re_ else "–"
        hand = f"{hd['in1']}/{hd['n']} · 최대 {hd['max']} cm" if hd else "–"
        cand = " · ".join(f"{k} {v}" for k, v in sorted(s.get("cand", {}).items(), key=lambda kv: "통과경계동적실패채점 안 함".find(kv[0]))) or "–"
        sure = f"{s['sure_ok']}/{s['sure_n']} 실패" if "sure_ok" in s else "–"
        rows.append(f"<tr><td><a href='{html.escape(r['dir'])}/index.html'>{html.escape(r['dir'].split('_', 1)[0])}. {html.escape(r['title'])}</a></td>"
                    f"<td>{html.escape(r.get('date', ''))}</td><td class='n'>{real}</td><td class='n'>{hand}</td>"
                    f"<td>{html.escape(cand)}</td><td class='n'>{sure}</td></tr>")
        cards.append(f"<a class='card' href='{html.escape(r['dir'])}/index.html'><div class='t'>{html.escape(r['dir'].split('_', 1)[0])}. "
                     f"{html.escape(r['title'])} <span class='date'>{html.escape(r.get('date', ''))}</span></div>"
                     f"<div class='s'>{html.escape(r.get('settings', ''))}</div><div class='d'>{html.escape(r.get('note', ''))}</div></a>")
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>시뮬2 결과 보기</title>
<style>
:root {{ --bg:#faf9f5; --fg:#1f1e1c; --mute:#6b6862; --line:#e3e0d8; --card:#fff; --accent:#c8553d; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1c1b19; --fg:#ecebe6; --mute:#a19e96; --line:#3a3833; --card:#262522; --accent:#e07a5f; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif; }}
main {{ max-width:1040px; margin:0 auto; padding:32px 16px 48px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} .sub {{ color:var(--mute); margin:0 0 20px; }}
h2 {{ font-size:15px; margin:28px 0 10px; color:var(--mute); font-weight:600; }}
.wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:14px; background:var(--card); border:1px solid var(--line); }}
th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ color:var(--mute); font-weight:600; white-space:nowrap; }} td.n {{ white-space:nowrap; font-variant-numeric:tabular-nums; }}
td a {{ color:inherit; font-weight:600; }}
a.card {{ display:block; text-decoration:none; color:inherit; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin:0 0 8px; }}
a.card:hover {{ border-color:var(--accent); }} .t {{ font-weight:600; }} .date {{ color:var(--mute); font-weight:400; font-size:13px; }}
.s {{ font-size:13px; color:var(--accent); }} .d {{ color:var(--mute); font-size:14px; }}
ul {{ padding-left:20px; color:var(--mute); }}
</style></head><body><main>
<h1>시뮬2(캡슐) 결과 보기</h1>
<p class="sub">벽 1102-01 P2(빨강) · 재영 체형 · 서버 실행. 새 결과가 나오면 번호가 하나씩 늘어난다. 숫자는 폴더의 결과 파일에서 매번 다시 센 값.</p>
{RULE16}
<h2>발전 기록</h2>
<div class="wrap"><table>
<tr><th>보기</th><th>날짜</th><th>실제 12개<br>통과 / 가능 / 채점 안 함</th><th>손이 돌 속 1 cm↑<br>(손 수 · 최대 깊이)</th><th>재영님 후보 58개</th><th>확실한 실패</th></tr>
{''.join(rows)}
</table></div>
<ul>
<li>실제 12개는 영상에서 성공한 동작: 통과·가능이 많을수록 맞음. 채점 안 함 = 시작 자세를 못 풂.</li>
<li>손이 돌 속: 마지막 자세에서 화면의 손 막대 중심선이 잡은 홀드 메시 안에 1 cm 넘게 들어간 손의 수(실제 동작 + 공중 발 추정, 손 2개씩). 0에 가까울수록 좋음.</li>
<li>확실한 실패는 10/10 실패여야 맞음. 판정: 통과 ≤ 1.0, 경계 ≤ 1.15, 동적 ≤ 3.0, 그 위나 안 닿으면 실패.</li>
</ul>
<h2>보기 열기</h2>
{''.join(cards)}
{send_cards}
</main></body></html>
"""


def build():
    runs = json.loads(REG.read_text(encoding="utf-8"))
    wall = load_js(VIEW / TEMPLATE / "wall.js")
    for r in runs:
        d = VIEW / r["dir"]
        fix_running(d)
        r["stats"] = stats(d, wall)
        print(r["dir"], r["stats"])
    REG.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
    (VIEW / "시작.html").write_text(page(runs), encoding="utf-8")


def add_run(zpath, inner, name, title, settings, note, date):
    runs = json.loads(REG.read_text(encoding="utf-8"))
    num = max(int(r["dir"].split("_", 1)[0]) for r in runs) + 1
    d = VIEW / f"{num}_{name}"
    if d.exists():
        sys.exit(f"{d} already exists")
    (d / "data").mkdir(parents=True)
    for f in ("index.html", "wall.js", "skin.js"):
        shutil.copy(VIEW / TEMPLATE / f, d / f)
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if not n.startswith(inner + "/") or n.endswith("/") or ".." in n:
                continue
            rel = n[len(inner) + 1:]
            if rel != "manifest.js" and not (rel.startswith("data/") and rel.count("/") == 1 and rel.endswith(".js")):
                continue
            (d / rel).write_bytes(z.read(n))
    ix = d / "index.html"
    t = ix.read_text(encoding="utf-8")
    old = t[t.index("<title>") + 7:t.index("</title>")]
    ix.write_text(t.replace(f"<title>{old}</title>", f"<title>{num} {title}</title>", 1)
                  .replace(f"<h1>{old}</h1>", f"<h1>{num} {title}</h1>", 1), encoding="utf-8")
    runs.append({"dir": d.name, "title": title, "date": date, "settings": settings, "note": note})
    REG.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
    print("added", d)
    build()


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "add":
        z, inner, name, title, settings, note = sys.argv[2:8]
        add_run(z, inner, name, title, settings, note, sys.argv[8] if len(sys.argv) > 8 else "")
