"""검수 + 진행 상황 페이지: 새 영상 요청(sim_send_1117) 결과 + 기존 실제 동작 12개를 문제별로 묶어 3D로 보고 주하님이 직접 체크.

  python3 review_page.py <풀어 둔 1117 서버 결과 폴더(out_1117_*)> <기존 실제 12 결과보기 폴더(3_손목수정)> <만들 폴더>

만드는 것: <폴더>/index.html (진행 상황 + 문제별 표 + 검수 칸), progress.js (review_status.json + 계산한 숫자), rows.js,
P2·P4/ (send_3d.py 의 3D 뷰어, 실제 12 는 P2 에 'v5ddd419cae9' 묶음으로 들어감).
진행 상황 글(실행·규칙 현황)은 이 폴더의 review_status.json 한 곳에서 고치고 다시 실행한다.
검수 체크는 브라우저 localStorage(키 sim_review_1117)에 남고, JSON 내보내기·불러오기로 옮긴다."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import send_3d as S  # noqa: E402

REAL12 = S.INPUTS / "jaeyoung_1113" / "real_moves.json"
KO_LIMB = {v: k for k, v in S.LIMB.items()}


def real_stances(sub):
    out = {}
    for f in (S.INPUTS / sub).glob("*.json"):
        m = json.loads(f.read_text(encoding="utf-8"))["meta"]
        out[(m["video_id"], m["move_no"])] = json.dumps((m.get("real") or {}).get("stance"), sort_keys=True)
    return out


def real12_rows(src, tmp):
    """기존 실제 성공 12개 (IMG_7089, 빨강 P2): 결과보기 3_손목수정(3번 방식)의 real_NN 판정과 3D 를 send_3d 의 줄 모양으로."""
    d = json.loads(REAL12.read_text(encoding="utf-8"))
    rows = []
    for i, mv in enumerate(d["moves"], 1):
        t = (src / "data" / f"real_{i:02d}.js").read_text(encoding="utf-8")
        body = json.loads(t[t.index("]=") + 2:].rstrip().rstrip(";"))
        key = f"real12_m{mv['move_no']:03d}"
        (tmp / key / "data").mkdir(parents=True)
        (tmp / key / "data" / "real.js").write_text(t, encoding="utf-8")
        moved = [KO_LIMB.get(x, x) for x in mv["moved"].split("+")]
        solved = body.get("start_solved", True)
        rows.append({"key": key, "src": "real12", "wall": "1102-01-P2", "done": True, "rank": None, "has_real": True, "dir": tmp / key,
                     "resp": {"current": {"solved": solved, "why": body.get("start_why") or ""}}, "start_why": body.get("start_why") or "",
                     "meta": {"video_id": mv["video_id"], "file_name": f"{mv['file_name']} · 기존 실제 동작 12", "move_no": mv["move_no"],
                              "real": {"moved": moved}},
                     "cands": [{"id": "real", "verdict": body.get("verdict"), "effort": body.get("effort"), "why": body.get("why") or "",
                                "rule": False, "moved": moved, "has3d": True}]})
    return rows


def client_rows(rows):
    old = {**real_stances("sim_send_1116/all_real"), **real_stances("sim_send_1116/last_real")}
    out = []
    for x in rows:
        m, p = x["meta"], S.PROB[x["wall"]][0]
        k = (m["video_id"], m["move_no"])
        now = json.dumps((m.get("real") or {}).get("stance"), sort_keys=True)
        solved = x["done"] and (x["resp"] or {}).get("current", {}).get("solved", True)
        out.append({"key": x["key"], "p": p, "src": x["src"], "video": m["video_id"], "file": m["file_name"], "move": m["move_no"],
                    "unrel": bool(m.get("unreliable")), "off": m.get("off_list") or None, "done": x["done"], "solved": bool(solved),
                    "start_why": x["start_why"], "rank": x["rank"], "has_real": x["has_real"],
                    "in1116": x["src"] != "real12" and k in old, "chg1116": x["src"] != "real12" and k in old and old[k] != now,
                    "items": [{"id": c["id"], "v": c["verdict"], "e": c["effort"], "why": c["why"], "rule": c["rule"],
                               "moved": "+".join(S.LIMB.get(l, l) for l in c["moved"]),
                               "link": f"{p}/index.html#{x['key']}__{c['id']}" if c["has3d"] else None} for c in x["cands"]]})
    return out


def counts(rs):
    C = {}
    for r in rs:
        c = C.setdefault(r["p"], {"req": 0, "cand": 0, "real": 0, "unrel": 0, "used": 0, "nostart": 0, "nostart_used": 0, "wait": 0,
                                  "real12": 0, "real_v": {}, "real12_v": {}})
        if r["src"] == "real12":
            c["real12"] += 1
            v = r["items"][0]["v"] or "none"
            c["real12_v"][v] = c["real12_v"].get(v, 0) + 1
            continue
        c["req"] += 1
        c["cand"] += sum(i["id"] != "real" for i in r["items"])
        c["real"] += r["has_real"]
        c["unrel"] += r["unrel"]
        c["wait"] += not r["done"]
        c["nostart"] += r["done"] and not r["solved"]
        if not r["unrel"] and r["has_real"]:                 # 집계: 정합 실패·cut(실제 동작 없음) 제외
            c["used"] += 1
            c["nostart_used"] += r["done"] and not r["solved"]
            re_ = next((i for i in r["items"] if i["id"] == "real"), None)
            if re_ and r["done"]:
                v = re_["v"] or "none"
                c["real_v"][v] = c["real_v"].get(v, 0) + 1
    return C


def main():
    raw, src12, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    S.SET, S.REQ, S.OUTP = "1117", S.INPUTS / "sim_send_1117", "out_1117"
    rows = S.rows_of(raw)
    with tempfile.TemporaryDirectory() as tmp:
        rows += real12_rows(src12, Path(tmp))
        rows.sort(key=lambda x: (x["wall"], x["src"] != "real12", x["meta"]["video_id"], x["meta"]["move_no"], x["src"]))
        dst.mkdir(parents=True, exist_ok=True)
        for wall in S.PROB:
            S.build_viewer(rows, raw, dst, wall)
    rs = client_rows(rows)
    status = json.loads((HERE / "review_status.json").read_text(encoding="utf-8"))
    js = lambda v, d: f"window.{v}=" + json.dumps(d, ensure_ascii=False, separators=(",", ":")) + ";"
    (dst / "rows.js").write_text(js("ROWS", rs), encoding="utf-8")
    (dst / "progress.js").write_text(js("PROGRESS", {**status, "counts": counts(rs)}), encoding="utf-8")
    shutil.copy(HERE / "review_page.html", dst / "index.html")
    for p, c in counts(rs).items():
        print(p, json.dumps(c, ensure_ascii=False))
    print("->", dst / "index.html")


if __name__ == "__main__":
    main()
