"""wall3d.html + viewer.json/bin → 데이터를 안에 넣은 한 파일짜리 wall3d_full.html.
Jupyter /files/ 는 HTML 을 격리(sandbox)해서 열어 fetch 로 옆 파일을 못 읽기 때문."""
import base64, sys, os
d = sys.argv[1]
h = open(os.path.join(d, "wall3d.html"), encoding="utf-8").read()
meta = open(os.path.join(d, "viewer.json"), encoding="utf-8").read()
b64 = base64.b64encode(open(os.path.join(d, "viewer.bin"), "rb").read()).decode()
data = f'<script>window.META={meta};window.BIN="{b64}";</script>\n'
h = h.replace('<script type="importmap">', data + '<script type="importmap">', 1)
h = h.replace('await (await fetch("viewer.json")).json()', "window.META")
h = h.replace('await (await fetch("viewer.bin")).arrayBuffer()', "Uint8Array.from(atob(window.BIN), c => c.charCodeAt(0)).buffer")
open(os.path.join(d, "wall3d_full.html"), "w", encoding="utf-8").write(h)
print("wrote", round(len(h) / 2**20, 1), "MB")
