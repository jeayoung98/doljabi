"""작은 md -> html 변환 (제목, 표, 목록, 굵게, 코드, 링크, 그림): 브라우저에서 md가 안 읽힐 때 결과보기에 두는 용도. 순수 파이썬.
  python md_to_html.py <입력.md> <출력.html>"""
import html
import re
import sys
from pathlib import Path


def inline(t):
    t = html.escape(t)
    t = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r"<img alt='\1' src='\2' style='max-width:100%'>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<a href='\2'>\1</a>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", t)


def convert(md):
    out, i, lines = [], 0, md.splitlines()
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            n = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{n}>{inline(ln[n:].strip())}</h{n}>")
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            i -= 1
            head, body = rows[0], [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c) for c in r)]
            out.append("<div class=wrap><table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</table></div>")
        elif re.match(r"\s*([-*]|\d+\.)\s", ln):
            tag = "ol" if re.match(r"\s*\d+\.", ln) else "ul"
            items = []
            while i < len(lines) and re.match(r"\s*([-*]|\d+\.)\s", lines[i]):
                items.append(re.sub(r"^\s*([-*]|\d+\.)\s", "", lines[i]))
                i += 1
            i -= 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    return "\n".join(out)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    body = convert(src.read_text(encoding="utf-8"))
    title = next((re.sub(r"^#+\s*", "", l) for l in src.read_text(encoding="utf-8").splitlines() if l.startswith("#")), src.stem)
    dst.write_text(f"""<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{font:15px/1.6 system-ui,"Malgun Gothic",sans-serif;margin:0;background:#faf9f5;color:#1f1e1c}}main{{max-width:1040px;margin:0 auto;padding:24px 16px 48px}}
@media(prefers-color-scheme:dark){{body{{background:#1c1b19;color:#ecebe6}}td,th{{border-color:#3a3833!important}}a{{color:#e07a5f}}}}
h1{{font-size:21px}}h2{{font-size:17px;margin-top:26px}}.wrap{{overflow-x:auto}}table{{border-collapse:collapse;font-size:13.5px}}
td,th{{padding:5px 9px;border-bottom:1px solid #e3e0d8;text-align:left;vertical-align:top}}th{{color:#888}}code{{background:rgba(128,128,128,.15);padding:0 4px;border-radius:3px}}
</style><main><p><a href="시작.html">← 결과 모아보기</a></p>{body}</main></html>""", encoding="utf-8")
    print("written", dst)
