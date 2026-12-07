"""외곽선 도구에서 바꾼 '문제 소속'만 빠르게 반영 (3D 는 다시 안 만듦, 몇 초).
읽는 것: out/mesh3d/bkred_1102/outlines_1102-01.json 의
  - problems: [{pt_cm, problem_ids}]          점이 가리키는 홀드의 문제 소속
  - polygons[*].problem_ids (있을 때만)        그 외곽선 안에 있는 홀드의 문제 소속
쓰는 것: final/sim_export/holds_wall_cm.json, problems.json, problems/<id>.json, final/front_outlines.json
사용: python apply_problems.py
"""
import json, os
from matplotlib.path import Path as MPath

B = "out/mesh3d/bkred_1102/"; D = B + "final/"; OUTL = B + "outlines_1102-01.json"
J = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8"))
O = json.load(open(D + "front_outlines.json", encoding="utf-8"))
E = json.load(open(OUTL, encoding="utf-8")) if os.path.exists(OUTL) else {}
H = {h["hold_id"]: h for h in J["holds"]}


def area(p):
    return abs(sum(p[j][0] * p[i][1] - p[i][0] * p[j][1] for i, j in zip(range(len(p)), [len(p) - 1] + list(range(len(p) - 1))))) / 2


def hold_at(pt):                                         # 점을 품은 외곽선 중 가장 작은 홀드
    best, ba = None, 1e18
    for hid, o in O.items():
        for pl in o["polys_cm"]:
            if len(pl) >= 3 and MPath(pl).contains_point(pt):
                a = area(pl)
                if a < ba: best, ba = hid, a
    return best


def inner(pl):                                           # 외곽선 안의 점 하나
    xs = [q[0] for q in pl]; ys = [q[1] for q in pl]; c = (sum(xs) / len(xs), sum(ys) / len(ys))
    if MPath(pl).contains_point(c): return c
    for i in range(1, 12):
        for j in range(1, 12):
            p = (min(xs) + (max(xs) - min(xs)) * i / 12, min(ys) + (max(ys) - min(ys)) * j / 12)
            if MPath(pl).contains_point(p): return p
    return pl[0]


n = 0
for pg in E.get("polygons", []):
    if pg.get("kind") != "hold" or "problem_ids" not in pg: continue
    parts = pg.get("parts") or [pg["points_cm"]]
    for hid, o in O.items():
        main = max(o["polys_cm"], key=area) if o["polys_cm"] else None
        if hid in H and main and any(MPath(pp).contains_point(inner(main)) for pp in parts): H[hid]["problem_ids"] = list(pg["problem_ids"]); n += 1
for t in E.get("problems", []):
    hid = t.get("hold_id"); hb = H.get(hid)                          # 번호가 지금 홀드와 맞으면(점이 그 홀드 상자 안) 번호를 믿음
    if not (hb and all(hb["bbox_min_cm"][i] - 2 <= t["pt_cm"][i] <= hb["bbox_max_cm"][i] + 2 for i in (0, 1))):
        hid = hold_at(t["pt_cm"])                                     # 번호가 바뀌었으면(다시 만든 뒤) 점으로 찾음: 볼륨 위에 얹힌 홀드에서는 헷갈릴 수 있음
    if hid not in H and t.get("hold_id") in H: hid = t["hold_id"]      # 윤곽 파일에서 못 찾으면 이름으로
    if hid in H: H[hid]["problem_ids"] = list(t["problem_ids"]); n += 1
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bkred_problems import load_defs, problem_objects
O3 = B + "outlines3d_1102-01.json"
U3 = {h["hold_id"]: h.get("problem_ids", []) for h in (json.load(open(O3, encoding="utf-8")).get("holds", []) if os.path.exists(O3) else []) if h.get("user")}
P = dict(problems=problem_objects(load_defs(OUTL)))                  # 3D 문제 편집에서 만든·고친·지운 문제 반영
ids = {p["problem_id"] for p in P["problems"]}
for h in J["holds"]: h["problem_ids"] = [x for x in h["problem_ids"] if x in ids]
J["wall"]["problem_ids"] = [p["problem_id"] for p in P["problems"]]
for f in os.listdir(D + "sim_export/problems") if os.path.isdir(D + "sim_export/problems") else []:
    if f.endswith(".json") and f[:-5] not in ids: os.remove(D + "sim_export/problems/" + f)
for h in J["holds"]:                                              # 3D 에서 직접 그린 홀드(H1001~)의 문제 소속
    if h["hold_id"] in U3: h["problem_ids"] = [x for x in U3[h["hold_id"]] if x in ids]
for p in P["problems"]: p["target_hold_ids"] = [h["hold_id"] for h in J["holds"] if p["problem_id"] in h["problem_ids"]]
for p in P["problems"]:                                                     # 시작·탑 홀드는 이 문제에 들어 있는 것만
    for k_ in ("start_hold_ids", "top_hold_ids"): p[k_] = [x for x in p.get(k_) or [] if x in p["target_hold_ids"]]
json.dump(J, open(D + "sim_export/holds_wall_cm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(P, open(D + "sim_export/problems.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.makedirs(D + "sim_export/problems", exist_ok=True)
for p in P["problems"]:
    tg = set(p["target_hold_ids"])
    json.dump(dict(problem=p, wall=J["wall"], holds=[dict(hold_id=h["hold_id"], role="target" if h["hold_id"] in tg else "notTarget",
                                                          **{k: v for k, v in h.items() if k != "hold_id"}) for h in J["holds"]]),
              open(D + f"sim_export/problems/{p['problem_id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for hid, o in O.items():
    if hid in H: o["problem_ids"] = H[hid]["problem_ids"]
json.dump(O, open(D + "front_outlines.json", "w", encoding="utf-8"), ensure_ascii=False)
print("반영", n, "건")
for p in P["problems"]: print(p["problem_id"], p["name"], "target", len(p["target_hold_ids"]), p["target_hold_ids"])
