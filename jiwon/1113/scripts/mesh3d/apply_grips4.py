"""grips4.html 에서 그은 입구(선 + 깊이)를 4번 벽 시뮬 파일(final_wall4/sim_export)에 grips / grip_dirs 로 넣는다.
계수 정하는 방식은 (계수지정) 세션의 apply_relief.py 와 같음: 깊이 단계별 임시 계수 — 손 전체 1.0 · 손가락 전체 0.9 · 두 마디 0.75 · 한 마디 0.5 · 한 마디 미만 0.3, 방향은 그은 화살표(당기는 방향), 폭은 선 길이.
읽는 것: tripo/paint/paint_990004.json (화면이 저장한 것: grips, no_grip).  고치는 것: final_wall4/sim_export/holds_wall_cm.json, problems/1102-01-P2.json
사용: python apply_grips4.py"""
import glob, json, os, numpy as np
B = "out/mesh3d/bkred_1102/"; SRC = B + "final_wall4_v3/sim_export/"; SAVE = B + "tripo/paint/paint_990004.json"      # 11/13: v3 (문제 4개). final_wall4/, final_wall4_v2/ 는 주하에게 준 것이라 건드리지 않음
DEPTH = {"hand": ("손 전체", 1.0), "finger": ("손가락 전체", 0.9), "two": ("두 마디", 0.75), "one": ("한 마디", 0.5), "half": ("한 마디 미만", 0.3)}      # 깊은 것부터. 손가락 전체는 11/12 사용자 요청으로 추가 (계수는 임시값)
S = json.load(open(SAVE, encoding="utf-8")) if os.path.exists(SAVE) else dict(grips=[], no_grip=[]); by = {}; n = 0
for g in S.get("grips", []):
    a, b = np.array(g["a"], float), np.array(g["b"], float); d = np.array(g["dir"], float); d /= np.linalg.norm(d) + 1e-9; ko, coef = DEPTH.get(g.get("depth"), ("미정", None)); w = round(float(np.linalg.norm(b - a)), 1); e = by.setdefault(g["hold_id"], dict(grips=[], grip_dirs=[]))
    e["grips"].append(dict(a_cm=np.round(a, 2).tolist(), b_cm=np.round(b, 2).tolist(), dir=np.round(d, 3).tolist(), depth=g.get("depth"), depth_ko=ko, width_cm=w)); e["grip_dirs"].append(dict(dir=np.round(d, 3).tolist(), coef=coef, kind="pull", depth=g.get("depth"), width_cm=w)); n += 1
for fn in ["holds_wall_cm.json"] + sorted("problems/" + os.path.basename(f) for f in glob.glob(SRC + "problems/*.json")):
    D = json.load(open(SRC + fn, encoding="utf-8")); ids = {h["hold_id"] for h in D["holds"]}
    for h in D["holds"]:
        e = by.get(h["hold_id"], dict(grips=[], grip_dirs=[])); h["grips"] = e["grips"]; h["grip_dirs"] = e["grip_dirs"]; h.pop("no_grip", None)
        if h["hold_id"] in S.get("no_grip", []): h["no_grip"] = True      # 사람이 보고 '걸리는 턱 없음(눌러서 쓰는 홀드)'이라고 표시한 것
    json.dump(D, open(SRC + fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
lost = [k for k in by if k not in ids]; tg = [h for h in D["holds"] if h.get("problem_ids")]; todo = [h["source_id"] or h["hold_id"] for h in tg if not h["grips"] and not h.get("no_grip")]
print(f"입구 {n}개를 홀드 {len(by)}개에 넣음" + (f" · 그 자리 홀드가 없어진 입구: {lost}" if lost else "") + f" · 턱 없음 표시 {len(S.get('no_grip', []))}개")
print(f"문제 홀드 {len(tg)}개 가운데 아직 안 본 것 {len(todo)}개: {', '.join(todo)}")
for h in tg: print(f"  {h['source_id'] or h['hold_id']:6s} {'/'.join(p[-2:] for p in h['problem_ids']):9s} " + (", ".join(f"{DEPTH.get(g['depth'], ('미정',))[0]} {g['coef']} (폭 {g['width_cm']}cm, 방향 {g['dir']})" for g in h["grip_dirs"]) or ("턱 없음" if h.get("no_grip") else "아직 안 그음")))
