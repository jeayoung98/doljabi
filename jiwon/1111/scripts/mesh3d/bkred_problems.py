"""1102-01 검정·빨강 벽의 문제 목록. 3D 문제 편집(problem_viewer3d.html)에서 만든 문제(problem_defs)를 읽어 문제 객체로.
outlines_1102-01.json 의 problem_defs: [{problem_id, name, colors: [홀드 색], display_color: "#rrggbb"}]
없으면 기본 두 개 (검정 P1, 빨강 P2).
"""
import json, os

GYM, WALL_ID = "1102암장", "1102-01"
DEFAULT_DEFS = [dict(problem_id="1102-01-P1", name="검정 홀드 문제", colors=["black"], display_color="#2b2b2b"),
                dict(problem_id="1102-01-P2", name="빨강 홀드 문제", colors=["red"], display_color="#d63a2a")]
SEED_PROBLEM = {"black": "1102-01-P1", "red": "1102-01-P2"}      # 처음 확정한 K·R 홀드가 들어가는 문제 (사람이 옮기면 그게 우선)
COLOR_KO = dict(black="검정", red="빨강", blue="파랑", green="초록", yellow="노랑", orange="주황", purple="보라", pink="분홍",
                white="흰색", gray="회색", mint="민트", brown="갈색", other="기타")


def load_defs(outl_path):
    E = json.load(open(outl_path, encoding="utf-8")) if os.path.exists(outl_path) else {}
    defs = E.get("problem_defs") or DEFAULT_DEFS
    return [dict(d) for d in defs]


def problem_objects(defs):
    out = []
    for d in defs:
        cs = d.get("colors") or []
        nm = "·".join(COLOR_KO.get(c, c) for c in cs) or "색 미정"
        out.append(dict(problem_id=d["problem_id"], name=d.get("name") or d["problem_id"], gym=GYM, wall_id=WALL_ID, colors=cs,
                        display_color=d.get("display_color"), grade=d.get("grade"), start_hold_ids=d.get("start_hold_ids", []),
                        top_hold_ids=d.get("top_hold_ids", []),
                        note=d.get("note") or (f"문제 홀드 = 사람이 고른 {nm} 홀드. 시작 홀드 {', '.join(d.get('start_hold_ids') or []) or '미정'}, 탑(끝) 홀드 {', '.join(d.get('top_hold_ids') or []) or '미정'}"
                                               if d.get("start_hold_ids") or d.get("top_hold_ids") else f"문제 홀드 = 사람이 고른 {nm} 홀드. 시작·탑 홀드는 아직 지정 안 됨")))
    return out
