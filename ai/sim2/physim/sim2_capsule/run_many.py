"""Run a file that holds several requests (`requests`: 정재영's candidates.json, `moves`: real_moves.json) one request at
a time through request.py, and print one table.
usage: python run_many.py <wall xml or .sim.json> <file> [--hold-map map.json] [--only 1,2] [request.py options...]
--hold-map: {"A1102 hold id": "this wall's hold id"}; ids not in it are kept as they are.
Each part goes to out/<file stem>/<step or move number>/response.json; the table goes to out/<file stem>/summary.json."""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main():
    a = sys.argv[1:]
    wall, src = Path(a[0]), Path(a[1])
    rest, hold_map, only = a[2:], {}, None
    for opt in ("--hold-map", "--only"):
        if opt in rest:
            i = rest.index(opt)
            val = rest[i + 1]
            del rest[i:i + 2]
            if opt == "--hold-map":
                hold_map = {str(k): str(v) for k, v in json.loads(Path(val).read_text(encoding="utf-8")).items()}
            else:
                only = {int(v) for v in val.split(",")}
    data = json.loads(src.read_text(encoding="utf-8"))
    parts = data.get("requests") or data.get("moves")
    if not parts:
        raise SystemExit("파일에 requests / moves 목록이 없어요")
    out = HERE / "out" / src.stem
    out.mkdir(parents=True, exist_ok=True)

    def near(c):
        """A wall contact with no 3D point but a description ("#106 중심에서 왼쪽 약 0.4 m, 비슷한 높이") as {"hold",
        "right_m", "up_m"} (left / down are negative); None if the text has no hold number."""
        m = re.search(r"#(\d+)", c.get("about") or "")
        if not m:
            return None
        hid = hold_map.get(m.group(1), m.group(1))
        out = {"hold": hid, "right_m": 0.0, "up_m": 0.0}
        for word, key, sign in (("왼쪽", "right_m", -1), ("오른쪽", "right_m", 1), ("위", "up_m", 1), ("아래", "up_m", -1)):
            d = re.search(word + r"\D*?(\d+(?:\.\d+)?)\s*m", c["about"])
            if d:
                out[key] = sign * float(d.group(1))
        return out

    def remap(st):
        st = {l: ({**c, "near": near(c)} if c.get("type") == "wall" and c.get("point") is None and near(c) else c)
              for l, c in st.items()}
        return {l: ({**c, "id": int(hold_map.get(str(c["id"]), c["id"])) if str(hold_map.get(str(c["id"]), c["id"])).isdigit()
                     else hold_map.get(str(c["id"]), c["id"])} if c.get("type") == "hold" else c) for l, c in st.items()}

    table = []
    for i, part in enumerate(parts, 1):
        n = part.get("step") or part.get("move_no") or i
        if only and n not in only:
            continue
        req = {"wall": data.get("wall"), "body": data.get("body"), "current": {"stance": remap(part["current"]["stance"])},
               "candidates": [{"id": c["id"], "stance": remap(c["stance"])} for c in part["candidates"]]}
        d = out / str(n)
        d.mkdir(exist_ok=True)
        f = d / "request.json"
        f.write_text(json.dumps({k: v for k, v in req.items() if v is not None}, ensure_ascii=False, indent=1), encoding="utf-8")
        subprocess.run([sys.executable, str(HERE / "request.py"), str(wall), str(f), "--missing-hold", "skip",
                        "--out", str(d), *rest], check=False)
        r = json.loads((d / "response.json").read_text(encoding="utf-8")) if (d / "response.json").exists() else None
        for c in (r or {}).get("candidates", []):
            table.append({"part": n, "id": c["id"], "verdict": c.get("verdict"), "reason": c.get("reason"),
                          "effort": c.get("effort"), "expected": part.get("outcome") or ("pass" if part.get("coarse_pass") else None)})
    (out / "summary.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    graded = [t for t in table if t["verdict"]]
    ok = [t for t in graded if t["verdict"] in ("pass", "borderline", "dynamic")]
    print(f"\n{len(table)}개 후보, 채점 {len(graded)}개 (건너뜀 {len(table) - len(graded)}), feasible {len(ok)}개 -> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
