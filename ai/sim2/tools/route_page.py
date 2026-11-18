"""루트(run_route.py) 결과 모아보기 페이지: 루트마다 이어지는 GIF + 단계별 판정 표 + 3D 보기 링크. 읽기 전용, 순수 파이썬.

  python3 route_page.py <풀어 둔 out_route 폴더> <GIF 폴더> <만들 폴더> "<설정 글>"

<만들 폴더>/index.html, <루트>/ (3D 보기 폴더 복사), gif/<루트 GIF>. GIF 이름은 '루트<번호>_..._이어지는GIF.gif' (gifcap.js makeFlow).
결과보기/새영상/ 아래에 폴더째 두고 시작.html 에서 링크한다."""
import html
import json
import shutil
import sys
from pathlib import Path

KO = {"pass": ("통과", "#1fa046"), "borderline": ("경계", "#7d4fd0"), "dynamic": ("동적", "#d99200"), "fail": ("실패", "#d63a3a")}
PROB = {"1102-01-P2": "빨강 (P2)", "1102-01-P4": "파랑 (P4)"}


def load_js(p):
    t = p.read_text(encoding="utf-8")
    return json.loads(t[t.index("=") + 1:].rstrip().rstrip(";"))


def main():
    out, gifs, dst, settings = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "gif").mkdir(exist_ok=True)
    secs = []
    for d in sorted(p for p in out.iterdir() if (p / "manifest.js").exists()):
        no, wall, vid = d.name.split("_")
        if (dst / d.name).exists():
            shutil.rmtree(dst / d.name)
        shutil.copytree(d, dst / d.name, ignore=shutil.ignore_patterns("*.tmp", "progress.txt"))
        v = dst / d.name / "index.html"                    # open the item named in the link (#id), as send_3d.py does
        v.write_text(v.read_text(encoding="utf-8").replace(
            "applyManifest(); if (!manifest.items.length)",
            "applyManifest(); (function () { const id = decodeURIComponent(location.hash.slice(1)); const it = manifest.items.find(x => x.id === id);"
            " if (it) { openState.add(it.group); renderList(); select(id); } })(); if (!manifest.items.length)").replace(
            "setInterval(poll, 3000);", ""), encoding="utf-8")
        gif = next(gifs.glob(f"루트{no}_*_이어지는GIF.gif"), None)
        if gif:
            shutil.copy(gif, dst / "gif" / gif.name)
        items = load_js(d / "manifest.js")["items"]
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        s0 = summ[0]
        steps = [s for s in summ[1:]]
        ok = sum(s.get("verdict") in ("pass", "borderline", "dynamic") for s in steps)
        rows = []
        for it in items:
            v = KO.get(it.get("verdict"))
            lab = it["label"] if it["id"].endswith("s00") else it["label"].split(" · ", 1)[-1]
            chip = (f"<span class='chip' style='background:{v[1]}'>{v[0]}{'' if it.get('effort') is None else ' ' + str(it['effort'])}</span>"
                    if v and not it["id"].endswith("s00") else
                    ("<span class='chip' style='background:#8a93a3'>시작 자세 못 풂</span>" if not s0.get("start_solved") and it["id"].endswith("s00") else
                     "<span class='chip' style='background:#8a93a3'>채점 안 함</span>" if not v else "<span class='chip' style='background:#1fa046'>풀림</span>"))
            num = "시작" if it["id"].endswith("s00") else str(int(it["id"][-2:]))
            rows.append(f"<tr><td>{num}</td><td><a href='{html.escape(d.name)}/index.html#{html.escape(it['id'])}'>{html.escape(lab)}</a></td>"
                        f"<td>{chip}</td><td class='w'>{html.escape((it.get('why') or '')[:90])}</td></tr>")
        img = f"<img src='gif/{html.escape(gif.name)}' alt='루트 {no} 이어지는 GIF' loading='lazy'>" if gif else "<p class='mute'>GIF 없음</p>"
        secs.append(f"""<section class='route'>
<h2>루트 {no} · {PROB.get(wall, wall)} · {html.escape(vid)}</h2>
<p class='sum'>{len(steps)}단계 중 <b>가능 {ok}</b> · 실패(IK 로 이어 붙임) {len(steps) - ok} · 시작 자세 {'풀림' if s0.get('start_solved') else '<b>못 풂</b> (' + html.escape(s0.get('why') or '') + ')'}</p>
<div class='two'><div class='gif'>{img}</div>
<div class='tbl'><table><tr><th>단계</th><th>동작 (누르면 3D)</th><th>판정</th><th>이유</th></tr>{''.join(rows)}</table></div></div>
</section>""")
    (dst / "index.html").write_text(f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>루트 시뮬 결과</title>
<style>
:root {{ --bg:#faf9f5; --fg:#1f1e1c; --mute:#6b6862; --line:#e3e0d8; --card:#fff; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1c1b19; --fg:#ecebe6; --mute:#a19e96; --line:#3a3833; --card:#262522; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Malgun Gothic",sans-serif; }}
main {{ max-width:1200px; margin:0 auto; padding:28px 16px 48px; }} h1 {{ font-size:21px; margin:0 0 4px; }} h2 {{ font-size:17px; margin:0 0 4px; }}
.mute {{ color:var(--mute); font-size:13px; }} a {{ color:inherit; }}
.route {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin:18px 0; }}
.sum {{ font-size:14px; margin:0 0 10px; }}
.two {{ display:grid; grid-template-columns:440px 1fr; gap:16px; align-items:start; }}
.gif img {{ width:100%; max-width:440px; border-radius:8px; border:1px solid var(--line); display:block; }}
.tbl {{ overflow-x:auto; }} table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ padding:4px 6px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }} th {{ color:var(--mute); white-space:nowrap; }}
td.w {{ color:var(--mute); font-size:12px; }}
.chip {{ display:inline-block; padding:0 7px; border-radius:999px; font-size:12px; color:#fff; white-space:nowrap; }}
@media (max-width: 900px) {{ .two {{ grid-template-columns:1fr; }} }}
</style></head><body><main>
<p class="mute"><a href="../../시작.html">← 결과 모아보기</a></p>
<h1>재영님 루트 (스타트 → 탑) 시뮬 결과</h1>
<p class="mute">{html.escape(settings)}<br>
루트는 재영님이 거친 판정(닿음·균형·팔다리 길이)만으로 이어 붙인 자세(route_send, 172 cm). 단계마다 앞 단계의 끝 자세에서 이어서 판정하고,
실패한 단계는 IK 로 다음 자세에 옮겨 놓은 뒤 계속 간다. GIF: 문제 홀드 노랑, 이번에 잡을 홀드 청록, 마네킹 투명도 0.8, 실패 단계의 이동은 보간(물리 아님).</p>
{''.join(secs)}
</main></body></html>
""", encoding="utf-8")
    print("->", dst / "index.html")


if __name__ == "__main__":
    main()
