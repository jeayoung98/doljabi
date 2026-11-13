"""4번 벽 3판(final_wall4_v3, 문제 4개)의 인수인계 문서 HANDOVER.md 를 만들고 zip 으로 묶는다.
  바뀌지 않은 설명(좌표·필드·계산법·근거·용어)은 2판 문서(final_wall4_v2/HANDOVER.md, 읽기만 함)에서 그대로 가져오고, 문제·홀드·파일에 관한 부분은 3판 파일 값을 읽어 새로 쓴다.
  ★ final_wall4/, final_wall4_v2/ 와 그 zip 은 읽기만 한다. 쓰는 곳은 final_wall4_v3/HANDOVER.md 와 v3 zip 뿐.
순서: export_wall4_v3.py → grips4_export.py → (입구 긋기) → apply_grips4.py → push_faces.py --final <v3> --problem all → apply_friction4.py → check_mesh_vs_real.py <v3> → 이 스크립트
사용: python scripts/mesh3d/make_handover4_v3.py"""
import csv, json, os, re, time, zipfile
import numpy as np

B = "out/mesh3d/bkred_1102/"; D = B + "final_wall4_v3/"; S = D + "sim_export/"; TOP = "1102-01_wall4_final_v3"; ZIP = "out/mesh3d/1102-01_4번벽_문제4개_시뮬전달_v3_최종.zip"      # 11/13: 빨강 홀드 이름을 번호로 바꾼 최종본. 그 전 것은 ..._v3.zip (이름 R1~R9)
W = json.load(open(S + "holds_wall_cm.json", encoding="utf-8")); w = W["wall"]; H = W["holds"]; PR = json.load(open(S + "problems.json", encoding="utf-8"))["problems"]; PF = {p["problem_id"]: json.load(open(S + f"problems/{p['problem_id']}.json", encoding="utf-8")) for p in PR}
V2 = open(B + "final_wall4_v2/HANDOVER.md", encoding="utf-8").read(); fr = w["friction"]; cm = w["contact_model"]; up = np.array(w["floor_plane"]["normal"], float); off = w["floor_plane"]["offset_cm"]; g = np.array(w["gravity_unit_in_wall_frame"], float)
hgt = lambda x: float(np.array(x) @ up - off); nm = lambda h: (h["source_id"] + " (%s)" % h["hold_id"]) if h.get("source_id") else h["hold_id"]; byid = {h["hold_id"]: h for h in H}
KOC = dict(red="빨강", black="검정", gray="회색", yellow="노랑", orange="주황", green="초록", blue="파랑", mint="민트", pink="분홍", white="흰색", purple="보라"); KO = dict(front="앞", up="윗", left="왼쪽 옆", right="오른쪽 옆", down="밑"); DK = dict(hand="손 전체", finger="손가락 전체", two="두 마디", one="한 마디", half="한 마디 미만")
xs = np.array([h["center_cm"][0] for h in H]); x1, x2 = np.percentile(xs, [33, 67]); place = lambda h: "%s · %s" % (KOC.get(h["color"], h["color"]), "왼쪽" if h["center_cm"][0] < x1 else "오른쪽" if h["center_cm"][0] > x2 else "가운데")
gang = lambda d: float(np.degrees(np.arccos(np.clip(np.dot(d, g), -1, 1)))); gway = lambda d: "아래로" if gang(d) < 45 else "옆으로" if gang(d) < 135 else "위로(언더컷)"
T = [h for h in H if h["problem_ids"]]; ng = sum(len(h["grips"]) for h in H); nh = sum(bool(h["grips"]) for h in H); npf = sum(len(h.get("push_faces", [])) for h in H); nog = [h for h in H if h.get("no_grip")]; unseen = [h for h in T if not h["grips"] and not h.get("no_grip")]
lab = np.load(D + "face_hold_label.npy"); assert len(lab) == w["n_tris_wall"] + w["n_tris_holds"] and all("push_faces" in h for h in H) and all(("surface" in h) == bool(h["problem_ids"]) for h in H)
RED_OLD = {"H018": "R5", "H041": "R6", "H050": "R1", "H051": None, "H059": "R3", "H070": "R7", "H084": "R8", "H097": "R2", "H130": "R9", "H132": "R4"}      # 2판까지 쓰던 이름 (export_wall4_v3.py 의 RED_OLD 와 같음)
SHORT = {p["problem_id"]: p["name"].split(" (")[0].replace(" 홀드 문제", "") for p in PR}; multi = [h for h in T if len(h["problem_ids"]) > 1]; det = lambda k: sum(h["mesh_detail"] == k for h in H)
def sec(a, b=None): i = V2.index(a); j = V2.index(b, i + 1) if b else len(V2); return V2[i:j]
def sub(s, a, b, n=1): assert s.count(a) == n, (s.count(a), a[:60]); return s.replace(a, b)

# ---- 2판 문서에서 그대로 가져오는 부분 (값이 지금 파일과 같은지 확인)
s2 = sec("## 2. 좌표·단위·중력·바닥", "## 3. 읽는 순서"); assert json.dumps(w["gravity_unit_in_wall_frame"]) in s2 and json.dumps(w["floor_plane"]["normal"]) in s2 and str(off) in s2
s42 = sec("### 4-2. `wall` (벽)", "### 4-3. `holds[]` (홀드)")
s42 = re.sub(r"홀드 수 \(\d+\)", "홀드 수 (%d)" % len(H), s42); s42 = re.sub(r"이 폴더에 든 문제 \(`[^`]+` 하나\)", "이 폴더에 든 문제 (%d개)" % len(PR), s42); s42 = re.sub(r"벽 / 홀드 삼각형 수 \([\d,]+ / [\d,]+\)", "벽 / 홀드 삼각형 수 ({:,} / {:,})".format(w["n_tris_wall"], w["n_tris_holds"]), s42)
s42 = sub(s42, "| `data_version`, `data_version_note` | number, string | 판 번호 (2) 와 처음 판과 달라진 점 | |", "| `data_version`, `exported_at` | number, string | 판 번호 (3), 내보낸 때 | |"); assert "홀드 수 (%d)" % len(H) in s42 and "문제 (%d개)" % len(PR) in s42
s44 = sec("### 4-4. 입구", "## 5. 버티는 정도 계산하는 법"); i, j = s44.index("| # | x 범위 (cm) |"), s44.index("### 4-7. 마찰")
s44 = s44[:i] + "| # | x 범위 (cm) | 오버행 | tilt | 넓이 (m²) | 바닥에서 높이 (cm) | normal |\n|---|---|---|---|---|---|---|\n" + "".join("| %d | %d ~ %d | %+.0f° | %.1f° | %.1f | %d ~ %d | `%s` |\n" % (k, q["x_range_cm"][0], q["x_range_cm"][1], q["overhang_deg"], q["tilt_deg"], q["area_cm2"] / 1e4, q["height_range_cm"][0], q["height_range_cm"][1], q["normal"]) for k, q in enumerate(w["panels"])) + "\n오른쪽 끝은 벽을 x = 350cm 까지 늘린 판이 붙어 있어, 주 벽판(오버행 +10°)의 x 범위가 2판보다 넓습니다.\n\n" + s44[j:]
s44 = sub(s44, "넓이가 큰 순서로 2~6개.", "넓이가 큰 순서로 1~6개."); assert str(fr["foot"]["static"]) in s44 and str(fr["hand"]["static"]) in s44 and str(cm["hand_area_ref_cm2"]) in s44
s5 = sec("## 5. 버티는 정도 계산하는 법", "## 6. 빨강 문제 홀드"); e0 = byid["H059"]; E0 = e0["source_id"]; assert s5.count('x["source_id"] == "R3"') == 1 and s5.count("R3 윗면") == 3; s5 = s5.replace('x["source_id"] == "R3"', 'x["hold_id"] == "H059"').replace("R3 윗면", E0 + " 윗면"); f0 = next(f for f in e0["push_faces"] if f["facing"] == "up"); nd = f0["need_friction_down"]
s5 = re.sub(r"위 코드를 지금 파일로 돌린 값: .*\n", "위 코드를 지금 파일로 돌린 값: " + E0 + " (H059) 윗면은 넓이 %dcm², 기울기 %d°, 필요한 마찰 %s → 발(%s)은 %s, 손(%s)은 %s.\n" % (round(f0["area_cm2"]), round(f0["tilt_deg"]), nd, fr["foot"]["static"], "버팀(여유 %.2f)" % (1 - nd / fr["foot"]["static"]) if nd <= fr["foot"]["static"] else "미끄러짐", fr["hand"]["static"], "버팀" if nd <= fr["hand"]["static"] else "미끄러짐"), s5, count=1)
s5 = re.sub(r"- 빨강 문제에서 볼륨은 .*\n", "- 볼륨으로 표시한 것은 %s 입니다. R9·R4 는 각진 큰 빨강 볼륨, H032 는 가운데 위의 큰 검정 삼각 볼륨이고, 셋 다 걸리는 턱이 없어(`no_grip`) 누르는 면만으로 씁니다. 나머지 문제 홀드는 모두 \"hold\" 로 들어 있습니다 (사람이 하나씩 확인한 값은 아님).\n" % ", ".join(nm(h) for h in T if h["surface"] == "volume"), s5, count=1); assert s5.count("R9·R4 는") == 1; s5 = s5.replace("R9·R4 는", byid["H130"]["source_id"] + "·" + byid["H132"]["source_id"] + " 는"); assert "H032" in s5 and "K2" not in s5 and "윗면은 넓이 %d" % round(f0["area_cm2"]) in s5
s7 = sec("## 7. 값의 근거와 믿을 만한 정도", "## 8. 주의할 점과 아직 없는 것"); s7 = sub(s7, "| 홀드 위치·크기 | 사진 3D 복원 + 받은 3D 조각을 사람이 맞춤 |", "| 홀드 위치·크기 | 사진·영상 3D 복원(점 구름)에 맞춰 사람이 홀드마다 모양을 고르고 자리·크기를 조정 |")
s9 = sec("## 9. 용어", "## 10. 다시 만드는 순서")

# ---- 실측과 견준 값 (check_mesh_vs_real.py 가 만든 표)
MV = {r["hold_id"]: r for r in csv.DictReader(open(B + "mesh_vs_real_v3.csv", encoding="utf-8-sig"))}; fl = lambda x: float(x) if x not in ("", None) else None; mvrow = []; mvok = []; mvna = []
for h in sorted(T, key=lambda h: -hgt(h["center_cm"])):
    r = MV[h["hold_id"]]; dz, hi, lo, cov = fl(r["dz_med"]), fl(r["hi_pct"]), fl(r["lo_pct"]), fl(r["cover_pct"])
    if dz is None or cov < 30: mvna.append(nm(h))
    elif abs(dz) > 2 or hi + lo > 30: mvrow.append((abs(dz), "| %s | %s | %s | %s | %+.1f | %d%% / %d%% |\n" % (nm(h), place(h), r["top_mesh"], r["top_real"], dz, hi, lo)))
    else: mvok.append(nm(h))

# ---- 문제별 표
def grip_txt(h): return " · ".join("%s %s %s" % (DK[d["depth"]], d["coef"], gway(d["dir"])) for d in h["grip_dirs"]) or ("턱 없음" if h.get("no_grip") else "아직 안 봄")
def push_txt(h): return " · ".join("%s %d%s" % (KO[f["facing"]], round(f["area_cm2"]), "(%d°)" % round(f["tilt_deg"]) if f["facing"] == "up" else "") for f in h["push_faces"][:4])
t6 = ""
for p in PR:
    J = PF[p["problem_id"]]; tg = sorted((h for h in J["holds"] if h["role"] == "target"), key=lambda h: -hgt(h["center_cm"])); assert sorted(h["hold_id"] for h in tg) == p["target_hold_ids"]
    t6 += "### %s — `%s` (홀드 %d개)\n\n시작 `%s` · 탑 `%s` · 파일 `sim_export/problems/%s.json`\n\n| 홀드 | 색 · 자리 | 역할 | surface | 바닥에서 (cm) | 가로×세로×돌출 (cm) | 입구 (깊이 coef 방향) | 누르는 면 (넓이 cm², 큰 순 4개까지) | face_label |\n|---|---|---|---|---|---|---|---|---|\n" % (p["name"], p["problem_id"], len(tg), json.dumps(p["start_hold_ids"]), json.dumps(p["top_hold_ids"]), p["problem_id"])
    t6 += "".join("| %s | %s | %s | %s | %d | %d×%d×%d | %s | %s | %d |\n" % (nm(h), place(h), "시작" if h["hold_id"] in p["start_hold_ids"] else "탑" if h["hold_id"] in p["top_hold_ids"] else "", h["surface"], round(hgt(h["center_cm"])), round(h["width_cm"]), round(h["height_cm"]), round(h["protrusion_cm"]), grip_txt(h), push_txt(h), h["face_label"]) for h in tg) + "\n"
    if p["problem_id"].endswith("-P2"): t6 += "빨강 홀드의 이름 대조표 (이름은 `source_id` 필드, 문자열. `hold_id` 는 2판과 같음):\n\n| 이름 (`source_id`) | hold_id | 2판까지의 이름 | 색 · 자리 | 바닥에서 (cm) |\n|---|---|---|---|---|\n" + "".join("| %s | %s | %s | %s | %d |\n" % (h["source_id"], h["hold_id"], RED_OLD[h["hold_id"]] or "(이름 없었음)", place(h), round(hgt(h["center_cm"]))) for h in tg if h["hold_id"] in RED_OLD) + "\n가운데 위의 큰 검정 삼각 볼륨은 번호 이름이 없어 hold_id 인 H032 로 부릅니다 (2판 문서에서 K2 라고 부르던 것).\n\n"
tprob = "".join("| `%s` | %s | `%s` | %d | `%s` | `%s` |\n" % (p["problem_id"], p["name"], json.dumps(p["colors"]), len(p["target_hold_ids"]), json.dumps(p["start_hold_ids"]), json.dumps(p["top_hold_ids"])) for p in PR)
occl = sorted((h for h in H if h["cut_inside_other_ratio"] >= 0.005), key=lambda h: -h["cut_inside_other_ratio"]); others = sorted(h["hold_id"] for h in H if not h["problem_ids"]); notes = [h for h in H if h.get("push_note")]; mb = lambda f: os.path.getsize(D + f) / 2**20

doc = f"""# 인수인계: 1102암장 01 벽 · 문제 {len(PR)}개 (시뮬레이션 입력 데이터)

작성: 지원 · 받는 사람: 주하 (시뮬레이션) · **3판** · 만든 날: {time.strftime("%Y-%m-%d")} · 데이터 이름: "4번 벽" 완성본 (01 벽의 홀드 모양을 정리한 판)

> **3판입니다. 앞서 보낸 2판(`1102-01_4번벽_빨강문제_시뮬전달_v2.zip`, 폴더 `1102-01_wall4_final_v2/`)과 처음 판은 버리고 이 폴더만 쓰세요.** 판끼리 파일을 섞어 쓰지 마세요.
>
> | | 2판 | 3판 (이 폴더) |
> |---|---|---|
> | 문제 | 빨강 하나 | **{len(PR)}개**: {", ".join("%s (%d개)" % (SHORT[p["problem_id"]], len(p["target_hold_ids"])) for p in PR)} |
> | 홀드 | 84개 | **{len(H)}개**. 모양을 사진·점 구름에 맞춰 다시 정리함 (새로 만든 모양 {det("modeled")}개, 받은 3D {det("received3d")}개, 우리 3D {det("relief")}개). 자리·크기도 다시 맞춤 |
> | 빨강 문제 | 10개 | {len(PR[1]["target_hold_ids"])}개 (큰 검정 삼각 볼륨 H032 추가. 2판 문서에서 K2 라고 부르던 것). 나머지 10개는 hold_id 가 같지만 **모양·자리·값은 달라졌음** |
> | 홀드 메시 | 벽 위로 올라온 부분만 | **겉으로 보이는 면만**: 벽 속 부분에 더해, 볼륨·다른 홀드 위에 얹힌 홀드는 밑의 것 속으로 들어간 부분도 뺌. 밑에 깔린 쪽도 덮인 자리는 빠짐 |
> | 벽 | 판 5장 | 오른쪽 끝을 x = 350cm 까지 늘린 판이 붙음 |
> | 입구 (당기는 힘) | 16개 / 홀드 8개 | **{ng}개 / 홀드 {nh}개**, 턱 없음 {len(nog)}개 |
> | 누르는 면 | 빨강 홀드 10개에만 | **모든 홀드 {len(H)}개** (면 {npf}개) |
> | hold_id | | 문제에 안 든 조각의 이름이 일부 바뀜. 새 이름 `G3-21`, `N01` 등이 생김 (4-3-1). 2판의 hold_id 를 코드에 적어 두었다면 다시 읽을 것 |
> | 빨강 홀드의 이름 (`source_id`) | R1~R9 | **번호 이름으로 바뀜** ("3", "2", "109" …). hold_id 는 그대로. 대조표는 6장 |
> | 파일 구조·필드 이름·좌표·중력·바닥·마찰 | | **같음**. 문제 파일이 {len(PR)}개가 되었고, 홀드에 `place_name` 이 추가됨 |

**이 문서 하나가 기준입니다.** 이 폴더 안의 모든 파일, 모든 필드, 단위, 계산 방법, 값의 근거를 적었습니다. 사람이 읽어도 되고 AI 에게 그대로 넘겨도 됩니다.

> **AI 가 읽을 때 지켜야 할 것**
> 1. 숫자는 이 문서의 예시가 아니라 **JSON 파일 값을 읽어서** 쓴다. 이 문서의 숫자는 만든 날 기준으로 파일에서 뽑아 적은 것이다.
> 2. 길이 단위는 **cm**, 좌표는 **벽 좌표**다. 벽 좌표의 y 축은 **중력 방향이 아니다.** 중력은 반드시 `wall.gravity_unit_in_wall_frame` 을 쓴다 (2장).
> 3. 메시를 trimesh 로 읽을 때 `process=False` 를 꼭 준다. 안 주면 꼭짓점이 합쳐지면서 면 순서가 바뀌어 `face_hold_label.npy` 와 어긋난다.
> 4. 홀드 메시의 **삼각형 감기 방향(법선)을 믿지 않는다.** 뒤집힌 삼각형이 섞여 있다. 면이 보는 방향이 필요하면 `push_faces[].normal` 을 쓴다 (이미 바로잡은 값).
> 5. **문제는 {len(PR)}개이고, 홀드 하나가 여러 문제에 들 수 있다.** 홀드의 역할(`role`)은 문제 파일마다 다르다. 문제를 하나 고른 뒤 그 문제 파일(`problems/<problem_id>.json`)의 `role` 로 판단한다.
> 6. **홀드 메시는 겉으로 보이는 면만 있다.** 벽 속 부분은 없는 것으로 치고, 볼륨이나 다른 홀드 위에 얹힌 홀드는 그 밑의 것 속으로 들어간 부분도 없는 것으로 친다 (모든 홀드 {len(H)}개에 똑같이 적용). 누르는 면도 그 메시로만 계산했다.
> 7. 필드가 없을 수 있다. `surface` 는 **문제 홀드 {len(T)}개에만** 있고, `no_grip`·`push_note` 는 해당하는 홀드에만 있다. `.get()` 으로 읽고 없으면 "정보 없음"으로 처리한다 (0 이나 빈 값으로 가정하지 않는다).
> 8. 계수와 마찰 값은 **전부 임시값**이다. 근거와 신뢰도는 7장에 있다. 값을 고정된 상수로 코드에 옮겨 적지 말고 파일에서 읽는다.
> 9. 이 문서에 없는 내용을 지어내지 않는다. 모르는 것은 8장 "아직 없는 것"에 적혀 있다.

---

## 0. 한눈에

| 항목 | 값 |
|---|---|
| 벽 | 1102암장 01 벽 (검정·빨강 홀드 벽), `wall_id` = `{w["wall_id"]}` |
| 문제 | {len(PR)}개 (아래 표) |
| 홀드 수 | {len(H)}개. 그중 어느 문제에든 든 홀드 {len(T)}개, 어느 문제에도 안 든 홀드 {len(H) - len(T)}개 |
| 좌표·단위 | 벽 좌표, cm |
| 중력 (벽 좌표 단위 벡터) | `{json.dumps(w["gravity_unit_in_wall_frame"])}` |
| 바닥 | `normal·X = {off}` 인 평면, normal = `{json.dumps(w["floor_plane"]["normal"])}` |
| 당기는 힘 정보 (입구) | 입구 {ng}개 / 홀드 {nh}개, 턱 없음 {len(nog)}개. 사람이 3D 위에서 그음 |
| 누르는 힘 정보 (누르는 면) | 모든 홀드 {len(H)}개에 면 {npf}개. 겉으로 보이는 메시에서 자동 |
| 벽 판 | {len(w["panels"])}장. 메시에서 자동 |
| 마찰 계수 | 발 {fr["foot"]["static"]} / {fr["foot"]["kinetic"]}, 손 {fr["hand"]["static"]} / {fr["hand"]["kinetic"]} (정지 / 미끄러지는 중). 논문 값, 임시 |

| problem_id | 이름 | colors | 홀드 | 시작 | 탑 |
|---|---|---|---|---|---|
{tprob}
여러 문제에 같이 든 홀드: {", ".join("%s (%s)" % (nm(h), " · ".join(SHORT[i] for i in h["problem_ids"])) for h in multi)}.

시뮬이 읽을 파일은 **문제마다 `sim_export/problems/<problem_id>.json` 하나**입니다. 벽 정보, 문제 정보, 모든 홀드(그 문제 기준 역할 포함)가 다 들어 있습니다. 메시는 그 JSON 이 가리키는 경로에서 읽습니다.

---

## 1. 폴더 안의 파일

```
{TOP}/
├─ HANDOVER.md                      이 문서
├─ wall_cm_full.ply                 벽 + 모든 홀드를 한 파일에 ({mb("wall_cm_full.ply"):.0f} MB, 삼각형 {len(lab):,}개)
├─ face_hold_label.npy              wall_cm_full.ply 의 면마다 홀드 번호. int32, 길이 = 면 수. 0 = 벽
├─ check_roles.png                  확인 그림: 정면에서 본 벽. 테두리 색 = 문제, 글자 = 홀드 이름과 문제 번호
├─ check_push_faces.jpg             확인 그림: 모든 홀드의 누르는 면 (색 = 면이 보는 쪽)
├─ parts/
│  ├─ wall.ply                      벽만 (평평한 판 + 오른쪽 연장 판, 삼각형 {w["n_tris_wall"]:,}개)
│  └─ <hold_id>.ply                 홀드 하나당 메시 하나 ({len(H)}개). 예: H018.ply, L05.ply, R20-2.ply, G4-41.ply, N02.ply
└─ sim_export/
   ├─ problems/<problem_id>.json    ★ 메인 ({len(PR)}개). {{ problem, wall, holds[] }} — holds 에 그 문제 기준 role 이 붙어 있음
   ├─ holds_wall_cm.json            {{ wall, holds[] }} — 위와 같은 내용에서 role 만 없는 것 (문제와 상관없는 공통 정보)
   └─ problems.json                 {{ problems: [problem × {len(PR)}] }} — 문제 목록
```

- 문제 파일 {len(PR)}개와 `holds_wall_cm.json` 의 `wall` 과 `holds` 는 같은 값입니다. 차이는 문제 파일에만 `problem` 과 홀드의 `role` 이 있다는 것뿐입니다.
- 이 폴더에 **없는 것**: 충돌용 메시, 장면 파일(MJCF 등), 사람 모델, 사진 카메라 정보.

---

{s2}## 3. 읽는 순서 (바로 쓰는 예)

```python
import numpy as np, trimesh
problems = json.load(open(D + "sim_export/problems.json", encoding="utf-8"))["problems"]
for p in problems:
    print(p["problem_id"], p["name"], "홀드", len(p["target_hold_ids"]), "시작", p["start_hold_ids"], "탑", p["top_hold_ids"])

# 위 2장의 J 는 빨강 문제 파일이다. 다른 문제는 파일 이름만 바꾸면 된다: D + "sim_export/problems/" + problem_id + ".json"
problem, holds = J["problem"], J["holds"]
targets = [h for h in holds if h["role"] == "target"]            # 이 문제에서 잡아도 되는 홀드
others  = [h for h in holds if h["role"] == "notTarget"]         # 잡으면 안 되지만 몸·발이 닿을 수 있는 물체 (다른 문제의 홀드 포함)
print(problem["name"], "target", len(targets), "notTarget", len(others))

def height_cm(X):                                                # 바닥에서 높이
    return float(np.asarray(X, float) @ np.array(fp["normal"]) - fp["offset_cm"])
for h in sorted(targets, key=lambda h: height_cm(h["center_cm"])):
    state = "입구 %d개" % len(h["grips"]) if h["grips"] else "턱 없음" if h.get("no_grip") else "아직 안 봄"
    print(h["hold_id"], h["source_id"], "높이 %.0fcm" % height_cm(h["center_cm"]), state, "누르는 면", len(h["push_faces"]))

wall_mesh = trimesh.load(D + wall["mesh_wall"], process=False)                         # 벽만
hold_mesh = {{h["hold_id"]: trimesh.load(D + h["file"], process=False) for h in holds}}  # 홀드별 (단위 cm, 벽 좌표, 겉으로 보이는 면만)

# 전체 메시의 면 → 어느 홀드인지
full = trimesh.load(D + wall["mesh_full"], process=False)        # process=False 필수
label = np.load(D + wall["face_hold_label"])                     # int32, 길이 = len(full.faces), 0 = 벽
by_label = {{h["face_label"]: h["hold_id"] for h in holds}}        # 번호 → hold_id
assert len(label) == len(full.faces)
face_i = 1000000                                                 # 아무 면 하나
print("면", face_i, "→", by_label.get(int(label[face_i]), "벽"))
```

---

## 4. JSON 필드 전체

표의 "누가" 칸: **자동** = 메시·복원에서 계산, **사람** = 사람이 지정, **논문** = 문헌 값, **가정** = 근거 없이 정한 값.

### 4-1. `problem` (문제)

| 필드 | 타입 | 뜻 | 누가 |
|---|---|---|---|
| `problem_id` | string | 문제 ID (= wall_id + "-P" + 번호). P5(보라)는 없음 | |
| `name` | string | 문제 이름 | 사람 |
| `gym`, `wall_id` | string | 암장, 벽 ID | |
| `colors` | string[] | 문제 홀드 색 | 사람 |
| `display_color` | string | 화면 표시용 색 (#rrggbb). 시뮬에는 안 써도 됨 | |
| `grade` | string \\| null | 난이도. 모두 `null` (안 정함) | |
| `target_hold_ids` | string[] | 이 문제의 홀드 (hold_id 목록) | 사람 |
| `start_hold_ids` | string[] | 시작 홀드 (1~2개) | 사람 |
| `top_hold_ids` | string[] | 탑(끝) 홀드 | 사람 |
| `note` | string | 사람이 읽는 메모 | |

문제의 색과 홀드의 색이 다를 수 있습니다. 검정 문제에 회색·빨강 홀드가, 빨강 문제에 검정 볼륨(H032)이 들어 있습니다. 소속은 색이 아니라 `target_hold_ids` (또는 홀드의 `problem_ids`)로 판단하세요.

{s42}### 4-3. `holds[]` (홀드)

모든 홀드에 있는 필드:

| 필드 | 타입 | 뜻 | 누가 |
|---|---|---|---|
| `hold_id` | string | 홀드 ID. 벽 안에서만 유일. 이름 규칙은 4-3-1 | |
| `role` | "target" \\| "notTarget" | 그 문제 기준 역할. target = 잡아도 되는 홀드. **`problems/*.json` 에만 있고 파일마다 다름** | 사람 |
| `problem_ids` | string[] | 이 홀드가 target 인 문제들. 이 폴더의 문제 {len(PR)}개만 들어 있음. 빈 배열 = 어느 문제에도 안 든 홀드 | 사람 |
| `source_id` | string \\| null | 홀드 이름 (있는 홀드만). **문자열**이다. 빨강 문제 홀드는 번호 이름 ({", ".join('"%s"' % n for n in sorted((h["source_id"] for h in T if h["hold_id"] in RED_OLD), key=int))}: 6장의 대조표), 검정 홀드 일부는 K1, K3, K5, K6, K7 (벽을 처음 만들 때 프로그램이 붙인 번호). 없으면 null 이고 그때는 `hold_id` 로 부른다. 가운데 위의 큰 검정 삼각 볼륨은 이름 없이 `H032` 다 (2판의 K2). 2판까지 쓰던 R1~R9 는 없어졌다 | 사람 |
| `place_name` | string | 벽 만들기 화면에서 쓰는 자리 이름 (사람이 읽는 용). 예: "오른쪽 벽 조각 20 (2)", "새 홀드 G4-41 (흰색)" | |
| `color` | string | 홀드 색 이름 (red, black, gray, yellow, green, purple, blue, mint, white, pink, orange). 화면에 칠한 색에서 가장 가까운 이름 | 자동 + 사람 |
| `is_volume` | boolean | 크기로 자동 분류한 볼륨 여부. **믿지 말 것** → 문제 홀드는 `surface` 를 쓸 것 | 자동 |
| `file` | string | 홀드 메시 경로 (이 폴더 기준). 예: `parts/H018.ply` | |
| `face_label` | number | `face_hold_label.npy` 에서 이 홀드의 번호 | 자동 |
| `center_cm` | [x, y, z] | 홀드 꼭짓점 평균 | 자동 |
| `bbox_min_cm`, `bbox_max_cm` | [x, y, z] | 축 정렬 상자 (벽 좌표) | 자동 |
| `width_cm`, `height_cm` | number | 주변 벽면을 따라 잰 가로·세로 | 자동 |
| `protrusion_cm` | number | 주변 벽면에서 가장 많이 나온 높이 | 자동 |
| `wall_normal` | [x, y, z] | 홀드 주변 벽면의 법선 (단위 벡터, 벽 밖 방향) | 자동 |
| `wall_point_cm` | [x, y, z] | 홀드 주변 벽면 위의 한 점 (`wall_normal` 과 함께 그 자리의 벽 평면) | 자동 |
| `n_tris` | number | 홀드 메시 삼각형 수 | |
| `cut_below_wall_ratio` | number | 놓은 조각의 겉넓이 가운데 벽 속이라 잘라 낸 비율 (0~1). 참고용. 높이를 맞추려고 조각을 벽 속으로 밀어 넣은 홀드는 크게 나옴 | 자동 |
| `cut_inside_other_ratio` | number | 벽 위 겉넓이 가운데 다른 홀드·볼륨 속이라 더 잘라 낸 비율 (0~1). 0 = 겹친 홀드 없음 | 자동 |
| `hidden_by` | string[] | 이 홀드의 일부를 가린(겹친) 홀드의 hold_id 들. 많이 가린 순. 얹힌 홀드에는 밑의 볼륨이, 볼륨에는 그 위의 홀드들이 적힘. 겹친 홀드가 없으면 `[]` | 자동 |
| `mesh_detail` | "received3d" \\| "modeled" \\| "relief" | 홀드 모양의 출처: 받은 3D(Tripo) {det("received3d")}개 / 사진·점 구름 보고 새로 만든 모양 {det("modeled")}개 / 우리 3D 복원 {det("relief")}개 | |
| `shape_source` | string | 위를 사람이 읽는 말로 | |
| `note` | string \\| null | 메모 | |
| `hold_type` | string \\| null | 예전 홀드 종류 라벨. **쓰지 않음** | |
| `outline_cm` | null | **모두 null** (쓰지 않음) | |
| `grips` | Grip[] | 사람이 그은 입구 (4-4). 없으면 `[]` | 사람 |
| `grip_dirs` | GripDir[] | 당기는 힘 계수 (4-4). 없으면 `[]` | 사람 + 계수표 |
| `push_faces` | PushFace[] | 누르는 면 (4-5). **모든 홀드에 있음** | 자동 |
| `push_area_cm2` | number | 누를 수 있는 겉면 넓이 합 (벽 쪽을 보는 뒷면 제외) | 자동 |

일부 홀드에만 있는 필드:

| 필드 | 있는 홀드 | 타입 | 뜻 | 누가 |
|---|---|---|---|---|
| `surface` | 문제 홀드 {len(T)}개 | "hold" \\| "volume" | 닿는 면의 종류. volume 은 {", ".join(nm(h) for h in T if h["surface"] == "volume")} | 사람 |
| `no_grip` | {", ".join(nm(h) for h in nog)} | true | 사람이 보고 "걸리는 턱 없음"이라고 표시 | 사람 |
| `push_note` | {len(notes)}개 | string | 면 방향을 가운데 기준으로 맞춰 본 값과 안 맞는 넓이가 10% 넘는 홀드. 길게 휘었거나 오목한 모양이면 정상적으로도 붙는다 (8장) | 자동 |

`grips` 가 `[]` 일 때의 해석:
- `no_grip: true` 가 있으면 → 사람이 확인했고 걸리는 턱이 **없다** (눌러서 쓰는 홀드).
- `no_grip` 이 없으면 → **아직 안 본 홀드**다 (턱이 없다는 뜻이 아님). 문제에 안 든 홀드 {len(H) - len(T)}개 전부와, 문제 홀드 가운데 {len(unseen)}개({", ".join("%s: %s, %s" % (nm(h), place(h), " · ".join(SHORT[i] for i in h["problem_ids"])) for h in unseen)})가 여기에 해당.

#### 4-3-1. hold_id 와 번호

| 이름 모양 | 뜻 | `face_label` |
|---|---|---|
| `H###` (H018, H1003) | 우리 홀드 번호 | 그 숫자 (H018 → 18). 이름(`source_id`)의 번호와는 상관없다: 이름이 "3" 인 H018 의 face_label 은 18 |
| `L##`, `R##`, `R##-n` (L05, R20-2) | 번호 없는 받은 3D 조각 (왼쪽 벽 / 오른쪽 벽) | 이름에서 알 수 없음 → 필드를 읽을 것 |
| `G3-##`, `G2-##`, `G4-##` (G4-41) | 나중에 새로 놓은 받은 3D 홀드 (받은 묶음 이름) | 필드를 읽을 것 |
| `N##` (N02, N06) | 사진·점 구름을 보고 새로 만든 홀드 | 필드를 읽을 것 |

- **`face_label` 은 항상 필드를 읽는 것이 안전합니다.**
- 어느 문제에도 안 든 홀드 ID 목록 ({len(others)}개): {", ".join(others)}

{s44}{s5}## 6. 문제별 홀드

위에서 아래 순서입니다. "색 · 자리"의 왼쪽/가운데/오른쪽은 벽을 정면에서 볼 때입니다. 입구 칸의 방향은 중력 기준(아래로 = 위 턱을 아래로 당김, 옆으로, 위로 = 언더컷)이고, 누르는 면의 윗면 뒤 괄호는 중력 기준 기울기입니다. 전체 값은 JSON 에 있습니다.

{t6}---

{s7}## 8. 주의할 점과 아직 없는 것

메시:
- **홀드 메시는 겉으로 보이는 면만 있습니다** (모든 홀드 {len(H)}개). 높이를 맞추려고 조각을 벽 속으로 밀어 넣어 놓은 것이라, 벽 표면(`parts/wall.ply`)에서 잘라 벽 속 부분은 버렸습니다. 가장 가까운 벽 삼각형의 평면을 기준으로 잘라서, 벽 판이 꺾이는 자리 근처에서는 몇 cm 벽 속으로 남은 꼭짓점이 있을 수 있습니다 (넓이로는 홀드당 1% 미만).
- 그래서 홀드 메시는 **겉면만 있는 열린 메시**입니다. 벽 쪽 뒷면이 없어 닫힌 부피가 아닙니다. 홀드와 벽은 이어져 있지 않습니다.
- **볼륨이나 다른 홀드 위에 얹힌 홀드는 그 밑의 것을 기준으로 잘랐습니다.** 밑의 볼륨·홀드 속으로 들어간 부분은 버렸고, 밑에 깔린 쪽도 위의 홀드가 덮은 자리는 빠져 있습니다 (그 자리가 구멍으로 보임). 서로 겹친 홀드들은 바깥 껍데기만 남습니다. 겹쳐서 잘린 홀드는 {len(occl)}개이고, 문제 홀드로는 {", ".join("%s %d%%" % (nm(h), round(100 * h["cut_inside_other_ratio"])) for h in occl if h["problem_ids"])} 입니다 (`cut_inside_other_ratio`, 가린 홀드는 `hidden_by`).
- 속인지 판단하는 법: 그 점에서 벽 밖 쪽으로 쏜 선이 다른 홀드의 겉면을 홀수 번 지나면 속으로 봅니다. 긴 삼각형은 변 2cm 아래로 나눈 뒤 판단했습니다. 자른 뒤 다른 홀드 속에 남은 넓이는 홀드당 0.3% 이하입니다.
- 그래서 볼륨 H032 의 메시에는 구멍이 있습니다. 충돌용으로 볼륨을 닫힌 모양으로 쓰려면 위에 얹힌 홀드와 합쳐서 쓰거나 구멍을 메워 쓰세요.
- 홀드 삼각형이 약 {round(w["n_tris_holds"] / 1e4)}만 개로 많습니다. 충돌 계산에는 줄이거나 볼록 조각으로 바꿔 써야 합니다.
- 삼각형 감기 방향이 섞여 있습니다. 법선이 필요하면 `push_faces` 를 쓰거나 직접 바로잡으세요.
- PLY 꼭짓점 속성: `x y z` (double, cm), `nx ny nz` (double), `red green blue` (uchar). 면은 삼각형.
- `wall_cm_full.ply` = `parts/wall.ply` + 모든 홀드 메시를 이어 붙인 것입니다. 앞쪽 {w["n_tris_wall"]:,}개 면이 벽(번호 0)입니다.
- 벽의 오른쪽 연장 판(x 200~350cm, y −135~65cm)은 원래 벽보다 0~1.7cm 뒤에 있고 x 200~250 구간에서 원래 벽과 겹칩니다.

데이터:
- 누르는 면은 **어느 문제에도 안 든 홀드에도** 들어 있습니다. 그 홀드는 잡으면 안 되는 물체이지만 몸·발이 닿을 때 쓸 수 있습니다. 입구와 `surface` 는 문제 홀드에만 있습니다.
- 문제 홀드 가운데 {len(unseen)}개({", ".join(nm(h) for h in unseen)})는 입구를 아직 안 봤습니다. 턱이 없다는 뜻이 아닙니다.
- `push_note` 가 붙은 홀드 {len(notes)}개 ({", ".join(nm(h) for h in notes if h["problem_ids"])} 과 문제에 안 든 홀드 {sum(not h["problem_ids"] for h in notes)}개): 길게 휜 홀드나 안이 오목한 홀드는 면이 홀드 가운데 쪽을 보는 부분이 원래 있어서 이 표시가 붙습니다. 확인 그림(`check_push_faces.jpg`)에서 문제 홀드 앞쪽 절반을 훑어본 범위에서는 방향이 뒤집힌 홀드는 없었습니다. 전부 확인한 것은 아닙니다.
- {nm(byid["H050"])} 의 입구 2개는 끝점이 겉면에서 1.3~1.4cm 떠 있습니다 (입구를 그은 뒤 홀드를 3cm 옮김). 방향과 깊이는 그대로 쓸 수 있습니다.
- `is_volume` 은 크기로 자동 분류한 값이라 틀린 것이 있습니다. 문제 홀드는 `surface` 를 쓰세요. `surface` 도 {" · ".join(nm(h) for h in T if h["surface"] == "volume")} 만 사람이 볼륨으로 확인했고 나머지는 기본값 "hold" 입니다.
- **홀드 모양은 사진을 우선으로 맞춘 것이라 실측 점 구름과 두께가 다른 홀드가 있습니다.** 사진·영상 복원 점 구름과 같은 자리 높이를 견준 값입니다 ({time.strftime("%Y-%m-%d")} 측정. 점 구름은 턱 안쪽 같은 가려진 면이 없고 1~2cm 오차가 있음). 문제 홀드 {len(T)}개 가운데 눈에 띄게 다른 것 {len(mvrow)}개:

  | 홀드 | 색 · 자리 | 메시 최고 (cm) | 실측 최고 (cm) | 같은 자리 높이 차 가운데값 (cm, + = 메시가 두꺼움) | 3cm 넘게 높은 / 낮은 칸 |
  |---|---|---|---|---|---|
{"".join("  " + r for _, r in sorted(mvrow, reverse=True))}
  대체로 맞는 것 {len(mvok)}개: {", ".join(mvok)}. 실측 점이 적어 견주지 못한 것 {len(mvna)}개: {", ".join(mvna) or "없음"}.
  영향: 큰 앞면의 방향·넓이는 덜 영향을 받고, 옆면·윗면·밑면의 넓이와 기울기, `protrusion_cm` 이 실제와 다를 수 있습니다.

아직 없는 것:
- 충돌용 메시, 장면 파일, 사람 모델
- 홀드·볼륨·벽을 나눈 마찰 값 (암장에서 직접 재야 함)
- 홀드 표면 질감에 따른 마찰 보정
- 당기는 방향이 `dir` 에서 벗어날 때 줄이는 규칙
- 모서리 데이터 (5-1 참고: 누르는 면 계산으로 처리)
- 실제 등반 영상과 견준 검증

---

{s9}## 10. 다시 만드는 순서 (지원 쪽 참고)

`scripts/mesh3d/` 의 `export_wall4_v3.py` (4번 벽 상태 `tripo/pairs.json` → 이 폴더. 홀드를 벽 표면에서 자르고, 다른 홀드·볼륨 속 부분도 자름) → `grips4_export.py` (입구 긋는 화면 자료) → 사람이 입구 긋기 → `apply_grips4.py` → `push_faces.py --final <이 폴더> --problem all` → `apply_friction4.py` → `check_mesh_vs_real.py <이 폴더>` → `make_handover4_v3.py` (이 문서와 zip)
"""
doc = doc.replace("1102-01_wall4_final_v2/", TOP + "/").replace("`" + TOP + "/`) 과 처음 판은", "`1102-01_wall4_final_v2/`)과 처음 판은") if False else doc
doc = re.sub(r'D = "1102-01_wall4_final_v2/"', 'D = "%s/"' % TOP, doc); assert doc.count('D = "%s/"' % TOP) == 1 and "@@" not in doc
for old in ("빨강 문제 홀드 10개", "2판입니다. 처음 보낸"): assert old not in doc, old
bad = [m.group(0) for m in re.finditer(r"(?<![A-Za-z0-9])R[1-9](?![0-9A-Za-z-])", doc.replace("R1~R9", ""))]; assert sorted(bad) == sorted(v for v in RED_OLD.values() if v), bad      # 예전 이름 R1~R9 는 대조표에 한 번씩만
open(D + "HANDOVER.md", "w", encoding="utf-8").write(doc)
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for r, _, fs in os.walk(D):
        for f in fs: z.write(os.path.join(r, f), (TOP + "/" + os.path.relpath(os.path.join(r, f), D)).replace("\\", "/"))
print("HANDOVER.md %d자 · zip %s (%.1f MB, 파일 %d개)" % (len(doc), ZIP, os.path.getsize(ZIP) / 2**20, len(zipfile.ZipFile(ZIP).namelist())))
print("문제 %d개, 홀드 %d개 (문제 홀드 %d), 입구 %d개 / 홀드 %d개, 턱 없음 %s, 안 본 것 %s, 누르는 면 %d개" % (len(PR), len(H), len(T), ng, nh, [nm(h) for h in nog], [nm(h) for h in unseen], npf))
print("실측과 눈에 띄게 다른 문제 홀드 %d개, 맞는 것 %d개, 못 견준 것 %d개" % (len(mvrow), len(mvok), len(mvna)))
