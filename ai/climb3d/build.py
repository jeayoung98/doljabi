"""Bundle out3d/*.json and three.js into one self-contained viewer html (no network, works from file://)."""
import sys, json, re, base64, pathlib

src, tpl, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
vendor = pathlib.Path(__file__).parent / "vendor"
data = [json.load(open(p)) for p in sorted(src.glob("*.json"))]
# wall photo from plate.py as a data URI (file:// pages can't feed sibling image files to WebGL)
for d in data:
    d["plate"] = "data:image/jpeg;base64," + base64.b64encode((src.parent / "plates" / f"{d['samsung']}.jpg").read_bytes()).decode()
# each module in its own function scope (their private names collide); three.module.js ends in one
# alias-free `export { A, B, ... };` which becomes the returned namespace
three = (vendor / "three.module.js").read_text(encoding="utf-8").replace("export {", "return {", 1)
orbit = (vendor / "OrbitControls.js").read_text(encoding="utf-8")
orbit = re.sub(r"^import \{([^}]*)\} from 'three';", r"const {\1} = THREE;", orbit, flags=re.M)
orbit = orbit.replace("export { OrbitControls };", "return OrbitControls;")
html = tpl.read_text(encoding="utf-8").replace(
    "/*THREE*/", f"const THREE = (() => {{\n{three}\n}})();\nconst OrbitControls = (() => {{\n{orbit}\n}})();")
dst.write_text(html.replace("/*DATA*/[]", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
print(len(data), "pairs ->", dst)
