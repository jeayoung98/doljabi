"""추가분 1(모서리)의 인수인계 문서를 만들고 zip 으로 묶는다. edges4.py 다음에 돌린다.
  ★ 전달분(final_wall4 폴더와 1102-01_4번벽_빨강문제_시뮬전달.zip)은 읽기만 한다.
사용: python scripts/mesh3d/zip_edges4.py"""
import collections, json, os, zipfile
import numpy as np

B = "out/mesh3d/bkred_1102/"; D = B + "final_wall4/"; OUT = B + "final_wall4_addendum1_edges/"; PID = "1102-01-P2"
ZIP = "out/mesh3d/1102-01_4번벽_빨강문제_추가분1_모서리.zip"; TOP = "1102-01_wall4_addendum1_edges"
E = json.load(open(OUT + f"edges_{PID}.json", encoding="utf-8")); P = json.load(open(D + f"sim_export/problems/{PID}.json", encoding="utf-8")); R = E["rules"]
up = np.array(P["wall"]["floor_plane"]["normal"]); byh = {h["hold_id"]: h for h in P["holds"]}
KO = dict(front="앞면", up="윗면", left="왼쪽 옆면", right="오른쪽 옆면", down="밑면", back="뒷면")
order = sorted(E["holds"], key=lambda k: -(np.array(byh[k]["center_cm"]) @ up)); nm = lambda k: k + (" (%s)" % E["holds"][k]["source_id"] if E["holds"][k]["source_id"] else "")
allp = [p for r in E["holds"].values() for e in r["edges"] for p in e["pulls"]]; alle = [e for r in E["holds"].values() for e in r["edges"]]
n_edge = len(alle); n_cap = sum(p["pull_capable"] for p in allp); n_pin = sum(e["pinch_capable"] for e in alle); n_grab = sum(e["pinch_capable"] or any(p["pull_capable"] for p in e["pulls"]) for e in alle)
n_inc = sum(p["pull_capable"] and p["hook_kind"] == "incut" for p in allp); n_fri = n_cap - n_inc
why = collections.Counter(); [why.update([" ".join(w.split(" ")[:3]) if not w.startswith("모서리가 벽") else "모서리가 벽에서 덜 나옴" for w in p["why_not"]]) for p in allp]
why2 = collections.Counter(); [why2.update(["건너편 면이 덜 섰음" if w.startswith("건너편") else "모서리가 벽에서 덜 나옴" if w.startswith("모서리가 벽") else "모서리가 짧음" if w.startswith("모서리가 짧") else "감는 면과 벽 사이 틈이 좁음" if w.startswith("감는 면과 벽") else "손가락이 들어갈 깊이가 얕음" for w in p["why_not"]]) for p in allp]
rows = ""
for k in order:
    r = E["holds"][k]; caps = [(e, p) for e in r["edges"] for p in e["pulls"] if p["pull_capable"]]; pins = [e for e in r["edges"] if e["pinch_capable"]]
    base = "입구 %d개" % r["n_base_grips"] if r["n_base_grips"] else ("턱 없음" if r["no_grip"] else "입구 없음")
    tx = ["%s: %s, %s 감기 (벽과 %d°, %s), 길이 %dcm, 높이 %.0fcm, 깊이 %.0fcm" % (e["edge_id"].split("-")[-1], p["dir_ko"], KO[r["faces"][p["hook_face"]]["facing"]], round(p["hook_wall_angle_deg"]), "걸림" if p["hook_kind"] == "incut" else "마찰", round(e["length_cm"]), e["height_cm"], p["hook_depth_cm"]) for e, p in caps[:5]]
    if len(caps) > 5: tx.append("외 %d개" % (len(caps) - 5))
    tx += ["%s: 맞잡기 (두 면 %d° 꺾임)" % (e["edge_id"].split("-")[-1], round(e["angle_deg"])) for e in pins]
    rows += "| %s | %s | %s | %d | %d | %s |\n" % (nm(k), r["surface"], base, len(r["edges"]), sum(e["pinch_capable"] or any(p["pull_capable"] for p in e["pulls"]) for e in r["edges"]), "<br>".join(tx) or "없음")
ex_h = "H130"; ex = E["holds"][ex_h]; ee, ep = next((e, p) for e in ex["edges"] for p in e["pulls"] if p["pull_capable"]); hf = ex["faces"][ep["hook_face"]]

doc = """# 추가분 1: 모서리 (1102암장 01 벽 · 빨강 홀드 문제 · 4번 벽)

작성: 지원 · 받는 사람: 주하 (시뮬레이션) · 만든 때: @@DATE@@

**이미 전달한 `@@BASEZIP@@` 은 한 글자도 바뀌지 않았습니다.** 이 폴더는 그 위에 얹어 쓰는 추가 자료입니다. 전달분의 `HANDOVER.md` 를 먼저 읽었다고 보고, 여기에는 추가된 것만 적습니다.

> **AI 가 읽을 때 지켜야 할 것**
> 1. 전달분 파일을 고치거나 덮어쓰지 않는다. 이 추가분은 `hold_id` 로 전달분의 `holds` 와 이어 붙여 **읽기만** 한다.
> 2. 좌표·단위·중력·바닥은 전달분과 같다 (벽 좌표, cm). 변환도 전달분 `HANDOVER.md` 2장의 것을 그대로 쓴다.
> 3. **모든 모서리를 잡을 수 있는 것이 아니다.** 모서리 @@NE@@개 가운데 잡을 수 있다고 본 것은 @@NGRAB@@개다. 반드시 `pull_capable` / `pinch_capable` 을 보고 쓴다.
> 4. 이 추가분에는 **새 계수가 없다.** 판정 기준과 버티는 정도는 전달분의 손 마찰(`wall.friction.hand.static` = @@MU@@)에서 계산한다 (4, 5장). 전달분의 마찰 값을 바꾸면 이 판정도 다시 해야 한다.
> 5. 여기의 `faces` 는 전달분의 `push_faces` 와 **다른 목록**이다 (번호가 다르다). 전달분의 면과 이으려면 `base_push_face_indices` 를 쓴다.
> 6. 크기 기준(높이·길이·깊이)은 정한 값(임시)이다. 바꾸고 싶으면 `why_not` 과 원래 숫자를 보고 다시 판정한다.
> 7. 빨강 문제 홀드 @@NH@@개만 있다. 다른 홀드는 이 파일에 없다 (모서리가 없다는 뜻이 아니다).

---

## 1. 무엇을, 왜

전달분에는 버티는 정보가 두 가지뿐이었습니다.

| 전달분에 있던 것 | 내용 |
|---|---|
| 당기는 힘 | 사람이 그은 입구(`grips`). 턱이 있는 홀드만 |
| 누르는 힘 | 넓은 면(`push_faces`) |

빠져 있던 것이 **모서리**입니다. 두 면이 만나는 볼록한 선에서는 손가락이 모서리를 넘어가 건너편 면을 누르며 당길 수 있고, 날카롭게 꺾인 곳은 양쪽에서 맞잡을 수 있습니다. 턱이 없는 볼륨(R9, R4)도 이렇게 쓸 수 있는데, 전달분에는 "턱 없음"만 적혀 있어 당길 방법이 없는 홀드로 읽혔습니다.

이 추가분은 **모서리가 어디 있는지, 그리고 그 모서리를 잡을 수 있는지 없는지**를 넣습니다. 전부 메시에서 자동으로 뽑았고 사람 손은 들어가지 않았습니다.

**벽 위로 올라온 부분만 썼습니다.** 4번 벽의 홀드는 높이를 맞추려고 조각을 벽 속으로 밀어 넣어 둔 것이라, 벽 속에 묻힌 부분은 실제로 없는 모양입니다. 그래서 홀드 메시를 벽 표면에서 잘라 벽 위 부분만으로 면과 모서리를 뽑았습니다. 전달분의 `parts/*.ply` 는 벽을 가로지르는 삼각형이 통째로 남아 있어 벽 속 부분이 조금 섞여 있습니다 (겉넓이 기준 홀드별 @@CUTS@@). 이 추가분의 높이·깊이·틈은 모두 벽 표면 기준입니다.

| 추가된 것 | 개수 |
|---|---|
| 모서리 | @@NE@@개 (빨강 문제 홀드 @@NH@@개) |
| 잡을 수 있는 모서리 | @@NGRAB@@개 |
| ㄴ 감아 당기는 방향 | @@NC@@개 (마찰로 버팀 @@NFRI@@개, 걸림 @@NINC@@개) |
| ㄴ 맞잡기 | @@NPIN@@개 |

---

## 2. 잡을 수 있는지 가르는 기준 (핵심)

**각도 두 개**로 가릅니다. 둘 다 전달분의 손 마찰 μ = @@MU@@ 에서 나옵니다. 마찰로 버틸 수 있는 각 = atan(μ) = @@CONE@@° 입니다.

### 2-1. 감아 당기기 = 건너편 면과 벽의 각

손가락이 모서리를 넘어가 건너편 면을 누릅니다. 그 면이 벽에서 얼마나 서 있는지(`hook_wall_angle_deg`, 그 면의 법선과 벽 법선 사이 각)로 갈립니다.

| 건너편 면과 벽의 각 | 판정 | 이유 |
|---|---|---|
| @@PWA@@° 미만 | 못 당김 | 벽과 나란히 당기면 미끄러짐 (필요한 마찰 1/tan(각) 이 @@MU@@ 를 넘음) |
| @@PWA@@° ~ 90° | 당길 수 있음, **마찰로 버팀** (`hook_kind: "friction"`) | 벽과 나란히 당길 때 필요한 마찰 = 1/tan(각). 55° → 0.70, 70° → 0.36, 90° → 0 |
| 90° 넘음 | 당길 수 있음, **걸림** (`hook_kind: "incut"`) | 면이 벽 쪽으로 꺾여 들어가 있어 마찰 없이도 걸림. 각이 클수록 벽 밖으로 당기는 힘도 버팀 |

@@PWA@@° = 90° − @@CONE@@°.

### 2-2. 맞잡기(핀치) = 두 면끼리의 각

모서리의 두 면을 양쪽에서 맞누릅니다. 두 면이 꺾인 각(`angle_deg`, 두 면 법선 사이 각)으로 갈립니다.

| 두 면이 꺾인 각 | 판정 | 이유 |
|---|---|---|
| @@PFA@@° 미만 | 못 맞잡음 | 누를수록 손이 바깥으로 밀려 빠짐 |
| @@PFA@@° 넘음 | 맞잡을 수 있음 | 필요한 마찰 = tan((180° − 각) / 2). 110° → 0.70, 140° → 0.36, 180° → 0 |

@@PFA@@° = 180° − 2 × @@CONE@@°.

### 2-3. 크기 조건 (정한 값)

각도 기준을 넘어도 아래에 못 미치면 못 잡는 것으로 봤습니다.

| 조건 | 값 | 뜻 |
|---|---|---|
| 모서리가 벽에서 떠 있는 높이 | @@R_H@@cm 넘게 | 홀드가 벽에서 조금만 나와 있으면 손가락이 넘어갈 자리가 없음 |
| 손가락이 들어갈 깊이 | @@R_D@@cm 넘게 | 건너편 면이 모서리에서 이만큼은 이어져야 함 |
| 모서리 길이 | @@R_L@@cm 넘게 | 손가락 두 개가 들어갈 길이 |
| 감는 면과 벽 사이 틈 | @@R_G@@cm 넘게 | 감는 면이 벽 쪽을 볼 때(90° 넘음)만. 그 틈으로 손가락이 들어가야 걸 수 있음 |

못 잡는다고 본 이유의 분포 (감아 당기는 방향 후보 @@NP@@개 가운데 @@NNO@@개): @@WHY@@

### 2-4. 모서리 하나에 방향이 둘

모서리는 어느 쪽 면을 감느냐에 따라 당기는 방향이 반대가 됩니다. 두 면이 벽에서 선 각이 다르면 **한쪽으로는 당길 수 있고 반대쪽으로는 못 당깁니다.** 그래서 볼록한 모서리마다 `pulls` 에 두 방향을 따로 적고 따로 판정했습니다.

예: `@@EXEID@@` (@@EXS@@ 의 긴 능선, 길이 @@EXLEN@@cm, 벽에서 @@EXH2@@cm 떠 있음)

| 방향 (`dir_ko`) | 감는 면 | 그 면과 벽의 각 | 벽과 나란히 당길 때 필요한 마찰 | 판정 |
|---|---|---|---|---|
@@EXBOTH@@
`dir_ko` 는 벽을 정면에서 볼 때의 방향입니다: 왼쪽으로 당김 / 오른쪽으로 당김 / 아래로 당김 / 위로 당김(언더컷). 감는 면이 거의 정면을 보면 "벽 쪽으로 누름"으로 적힙니다 (당기기가 아니라 누르기라 `pull_capable` 은 false).

---

## 3. 파일

```
1102-01_wall4_addendum1_edges/
├─ HANDOVER_ADDENDUM_1_edges.md     이 문서
├─ edges_@@PID@@.json            모서리 데이터
└─ check_edges.jpg                  확인 그림 (굵은 검정 선 = 잡을 수 있는 모서리, 화살표 = 감아 당기는 방향, 가는 회색 선 = 못 잡는 모서리)
```

전달분 폴더(`1102-01_wall4_final/`)와 나란히 두고 씁니다. 전달분 안에 넣지 않아도 됩니다.

---

## 4. JSON 필드 (`edges_@@PID@@.json`)

맨 위:

| 필드 | 타입 | 뜻 |
|---|---|---|
| `addendum`, `addendum_no` | "edges", 1 | 추가분 이름과 번호 |
| `made_at` | string | 만든 때 |
| `base` | { zip, folder, wall_id, problem_id } | 어느 전달분에 얹는 것인지 |
| `units`, `frame` | "cm", string | 전달분과 같은 벽 좌표 |
| `rules` | object | 뽑을 때 쓴 기준값. `hand_friction`, `friction_cone_deg`, `pull_min_hook_wall_angle_deg`(@@PWA@@), `pinch_min_fold_angle_deg`(@@PFA@@), `min_height_cm`, `min_depth_cm`, `min_grab_len_cm`, 그리고 면·모서리를 나눌 때 쓴 값 |
| `note` | string | 메모 |
| `holds` | { [hold_id]: HoldEdges } | 홀드별 데이터. 열쇠 = 전달분의 `hold_id` |

`holds[hold_id]`:

| 필드 | 타입 | 뜻 |
|---|---|---|
| `source_id` | string \\| null | 전달분의 `source_id` (R1~R9) |
| `surface` | "hold" \\| "volume" | 전달분의 `surface` |
| `cut_below_wall_ratio` | number | 전달분의 홀드 메시에서 벽 속이라 잘라 낸 겉넓이 비율 (0~1) |
| `n_base_grips` | number | 전달분에 있는 입구 수 (참고) |
| `no_grip` | boolean | 전달분에서 "턱 없음"으로 표시된 홀드인지 (참고) |
| `faces` | Face[] | 이 추가분에서 나눈 면 (넓이 큰 순) |
| `edges` | Edge[] | 모서리 (긴 순) |

`faces[i]` — 전달분 `push_faces` 와 같은 방식으로 나눴지만 두 가지가 다릅니다. 벽 쪽을 보는 **뒷면도 넣었고**(`facing: "back"`), 맞닿아 있고 방향 차이가 @@R_MINANG@@° 아래인 면은 **한 면으로 합쳤습니다** (모서리를 깎은 좁은 띠가 따로 면이 되어 진짜 모서리를 가리는 것을 막으려고).

| 필드 | 타입 | 뜻 |
|---|---|---|
| `index` | number | 이 목록에서의 번호 (`edges[].faces`, `pulls[].hook_face` 가 가리키는 번호) |
| `facing` | "front" \\| "up" \\| "left" \\| "right" \\| "down" \\| "back" | 면이 보는 쪽. 전달분과 같은 기준 + back = 벽 쪽을 봄 |
| `normal`, `push_dir` | [x, y, z] | 면이 보는 방향, 누르는 방향(= −normal) |
| `area_cm2` | number | 넓이 |
| `tilt_deg`, `wall_angle_deg` | number | 중력 기준 기울기, 벽 기준 각 (전달분과 같은 뜻) |
| `center_cm` | [x, y, z] | 면의 가운데 |
| `base_push_face_indices` | number[] | 전달분 `push_faces` 가운데 이 면과 방향이 20° 안인 것들의 번호. `[]` 이면 전달분에 없던 면 |

`edges[i]`:

| 필드 | 타입 | 뜻 |
|---|---|---|
| `edge_id` | string | 예: `H130-E1`. 홀드 안에서 긴 순서 |
| `faces` | [i, j] | 이 모서리에서 만나는 두 면 (`faces` 의 번호) |
| `a_cm`, `b_cm` | [x, y, z] | 모서리의 두 끝 |
| `path_cm` | [x, y, z][] | 모서리를 따라가는 점들 (3~16개, 고른 간격). 둥근 홀드는 모서리가 휘어 있어서 두 끝만으로는 부족함 |
| `length_cm` | number | 모서리 길이 (`path_cm` 을 이은 길이) |
| `chord_cm`, `raw_boundary_len_cm` | number | 두 끝 사이 직선 거리, 삼각형 경계를 그대로 잰 길이 (참고용) |
| `height_cm` | number | **모서리가 벽 표면에서 떠 있는 높이** |
| `angle_deg` | number | **두 면이 꺾인 각** = 두 면 법선 사이 각. 0 = 한 평면, 90 = 직각으로 꺾임, 클수록 날카로움 |
| `round_cm` | number | 모서리가 둥근 정도 (어림한 반지름). 작을수록 날카로움 |
| `convex` | boolean | 볼록한 모서리(능선)면 true. 오목한 골이면 false (잡을 수 없음) |
| `face_depth_cm` | [number, number] | 두 면 각각이 모서리에서 (모서리에 수직인 쪽으로) 얼마나 이어지는지. `faces` 와 같은 순서 |
| `pinch_capable` | boolean | **맞잡을 수 있는지** (2-2, 2-3 을 모두 넘으면 true) |
| `pinch_why_not` | string[] | 못 맞잡는 이유. true 면 `[]` |
| `pinch_need_friction` | number | 맞잡을 때 필요한 마찰 = tan((180° − angle_deg) / 2) |
| `pulls` | Pull[] | 이 모서리를 감아 당기는 방법. **볼록한 모서리마다 2개 (양쪽 방향 각각)**, 오목한 모서리는 `[]`. 한쪽만 될 수 있으므로 방향마다 `pull_capable` 을 따로 본다 (2-4) |

`pulls[i]` — 손가락이 `from_face` 쪽에서 모서리를 넘어가 `hook_face` 를 누르는 것:

| 필드 | 타입 | 뜻 |
|---|---|---|
| `kind` | "pull" | 항상 "pull" |
| `from_face`, `hook_face` | number | 손이 넘어오는 쪽 면, 손가락이 걸리는(누르는) 건너편 면 |
| `dir` | [x, y, z] | 당기는 방향 = 손이 홀드에 거는 힘의 방향 = `hook_face` 의 `push_dir` (단위 벡터) |
| `hook_wall_angle_deg` | number | **건너편 면과 벽의 각** (2-1 의 판정에 쓰는 값) |
| `hook_kind` | "friction" \\| "incut" | 마찰로 버팀 (90° 미만) / 걸림 (90° 넘음) |
| `need_friction_along_wall` | number | 벽과 나란히 당길 때 필요한 마찰 = 1/tan(각). 걸림이면 0 |
| `hook_depth_cm` | number | 손가락이 들어갈 깊이 = 건너편 면이 모서리에서 (모서리에 수직인 쪽으로) 이어지는 거리. 벽 표면에서 잘랐으므로 벽에 닿으면 거기서 끝남 |
| `hook_gap_to_wall_cm` | number \| null | 감는 면이 벽 쪽을 볼 때(90° 넘음) 그 면과 벽 사이 틈. 그 밖에는 null |
| `reach_level` | "half" \\| "one" \\| "two" \\| "finger" \\| "hand" | 위 깊이를 전달분 입구의 깊이 이름으로 옮긴 것 (1.5 / 3 / 5.5 / 9cm 경계, 정한 값). **입구의 계수(1.0~0.3)를 그대로 쓰면 안 됨** — 턱이 아니라 면을 감는 것이라 마찰로 계산 |
| `hook_area_cm2` | number | 건너편 면의 넓이 |
| `dir_ko` | string | 벽을 정면에서 볼 때 당기는 방향: 왼쪽으로 당김 / 오른쪽으로 당김 / 아래로 당김 / 위로 당김(언더컷) / 벽 쪽으로 누름 |
| `dir_vs_gravity_deg` | number | `dir` 과 중력의 각 (0 = 아래로, 90 = 옆으로, 180 = 위로) |
| `pull_capable` | boolean | **감아 당길 수 있는지** (2-1, 2-3 을 모두 넘으면 true) |
| `why_not` | string[] | 못 당기는 이유. true 면 `[]` |

---

## 5. 쓰는 법

전달분과 이어 붙이고, 모서리 하나의 버티는 정도를 계산하는 예입니다. 감아 당기기는 건너편 면을 누르는 것이라 계산식이 전달분의 누르는 힘과 같습니다.

```python
import json, numpy as np
BASE = "1102-01_wall4_final/"                     # 전달분을 푼 폴더
ADD = "1102-01_wall4_addendum1_edges/"            # 이 추가분을 푼 폴더
J = json.load(open(BASE + "sim_export/problems/@@PID@@.json", encoding="utf-8"))
E = json.load(open(ADD + "edges_@@PID@@.json", encoding="utf-8"))
wall = J["wall"]; holds = {h["hold_id"]: h for h in J["holds"]}
assert E["base"]["problem_id"] == J["problem"]["problem_id"] and all(k in holds for k in E["holds"])
assert abs(E["rules"]["hand_friction"] - wall["friction"]["hand"]["static"]) < 1e-9      # 판정에 쓴 마찰이 전달분과 같은지

# 잡을 수 있는 모서리만 고르기
for hid, r in E["holds"].items():
    ok = [e["edge_id"] for e in r["edges"] if e["pinch_capable"] or any(p["pull_capable"] for p in e["pulls"])]
    print(hid, r["source_id"], "모서리", len(r["edges"]), "→ 잡을 수 있는 것", len(ok))

def edge_pull_support(pull, F, wall):
    # pull = edges[i].pulls[j] (pull_capable 인 것), F = 실제로 당기는 힘의 방향(벽 좌표). 손으로만 쓴다
    F = np.asarray(F, float); F /= np.linalg.norm(F)
    mu = wall["friction"]["hand"]["static"]
    d = np.array(pull["dir"], float); d /= np.linalg.norm(d)
    cos_t = float(F @ d)
    if cos_t <= 1e-6:
        return dict(ok=False, need=None, margin=0.0)
    need = float(np.sqrt(max(0.0, 1 - cos_t ** 2)) / cos_t)          # tan θ
    return dict(ok=need <= mu, need=round(need, 3), margin=round(max(0.0, 1 - need / mu), 3))

h = E["holds"]["@@EXH@@"]                                               # @@EXS@@ (볼륨, 전달분에서는 턱 없음)
edge = next(e for e in h["edges"] if any(p["pull_capable"] for p in e["pulls"]))
pull = next(p for p in edge["pulls"] if p["pull_capable"])
print(edge["edge_id"], "길이", edge["length_cm"], "높이", edge["height_cm"], "건너편 면과 벽", pull["hook_wall_angle_deg"], "°", pull["hook_kind"], pull["dir_ko"])
print("면을 똑바로 누르는 방향으로 당기면:", edge_pull_support(pull, pull["dir"], wall))
wn = np.array(holds["@@EXH@@"]["wall_normal"]); side = np.array(pull["dir"]) - (np.array(pull["dir"]) @ wn) * wn   # 벽과 나란히(옆으로만) 당기는 경우
print("벽과 나란히 당기면:", edge_pull_support(pull, side, wall), "| 파일의 need_friction_along_wall =", pull["need_friction_along_wall"])
```

지금 파일로 돌린 값: `@@EXEID@@` 은 길이 @@EXLEN@@cm, 벽에서 @@EXH2@@cm 떠 있고, 건너편 면은 @@EXFAC@@(넓이 @@EXAREA@@cm², 벽과 @@EXWA@@°) 이라 @@EXKIND@@ 로 버팁니다. @@EXKO@@ 방향이고, 벽과 나란히 당길 때 필요한 마찰은 @@EXNEED@@ 입니다 (손 마찰 @@MU@@ 보다 작아 버팀).

같이 쓸 때 정할 것 (이 추가분은 정해 두지 않음):
- **입구와 겹칠 수 있습니다.** 사람이 그은 입구(전달분 `grips`)와 여기의 모서리가 같은 턱을 가리킬 수 있습니다. 같은 자리·같은 방향이면 입구를 우선하고, 모서리는 입구가 없는 곳에만 쓰는 것을 권합니다.
- **한 면에 모서리가 여러 개** 붙을 수 있습니다. 같은 `hook_face` 를 가리키는 `pulls` 는 방향이 같으므로, 손 하나는 그 가운데 한 곳에만 둡니다.

---

## 6. 결과 (빨강 문제 홀드, 위에서 아래)

| 홀드 | surface | 전달분의 당기기 | 모서리 | 잡을 수 있는 것 | 내용 |
|---|---|---|---|---|---|
@@ROWS@@
- R9, R4 는 전달분에서 "턱 없음"이었지만, 긴 능선을 감아 옆으로 당길 수 있는 것으로 나왔습니다.
- 맞잡을 수 있는 모서리는 @@NPIN@@개뿐입니다. 빨강 홀드는 둥근 덩어리라 두 면이 @@PFA@@° 넘게 꺾인 곳이 드뭅니다.

---

## 7. 주의할 점

- **계수가 없습니다.** 날카로운 모서리가 둥근 모서리보다 얼마나 더 잘 버티는지는 정하지 않았습니다. 지금은 각도로 가르고 마찰로 계산합니다.
- **판정은 손 마찰 @@MU@@ 에 묶여 있습니다.** 마찰 값이 바뀌면 @@PWA@@° 와 @@PFA@@° 도 바뀝니다.
- **모양은 정리한 3D 그대로**입니다. 받은 3D(Tripo) 조각은 실제 홀드와 모서리 위치·둥글기가 다를 수 있습니다.
- `round_cm` 은 어림값입니다 (모서리 둘레에서 어느 면에도 안 드는 띠의 폭을 꺾인 각으로 나눈 값). 판정에는 쓰지 않았습니다.
- 벽과 홀드가 만나는 선(홀드 밑동)은 모서리에 넣지 않았습니다.
- 빨강 문제 홀드 @@NH@@개만 뽑았습니다.

## 8. 다시 만드는 순서 (지원 쪽 참고)

`scripts/mesh3d/edges4.py` → `scripts/mesh3d/zip_edges4.py`. 둘 다 전달분 폴더는 읽기만 합니다.
"""
RP = {"DATE": E["made_at"][:16].replace("T", " "), "BASEZIP": E["base"]["zip"], "NH": len(E["holds"]), "NE": n_edge, "NC": n_cap, "NPIN": n_pin, "NGRAB": n_grab, "NINC": n_inc, "NFRI": n_fri, "PID": PID, "ROWS": rows,
      "MU": R["hand_friction"], "CONE": R["friction_cone_deg"], "PWA": R["pull_min_hook_wall_angle_deg"], "PFA": R["pinch_min_fold_angle_deg"], "R_H": R["min_height_cm"], "R_G": R["min_back_gap_cm"], "CUTS": ", ".join("%s %d%%" % (E["holds"][k]["source_id"] or k, round(100 * E["holds"][k]["cut_below_wall_ratio"])) for k in order), "R_D": R["min_depth_cm"], "R_L": R["min_grab_len_cm"], "R_MINANG": R["min_edge_angle_deg"],
      "NP": len(allp), "NNO": len(allp) - n_cap, "WHY": ", ".join("%s %d개" % kv for kv in why2.most_common()) + " (한 후보에 이유가 여러 개일 수 있음)",
      "EXH": ex_h, "EXS": ex["source_id"], "EXEID": ee["edge_id"], "EXLEN": round(ee["length_cm"]), "EXH2": round(ee["height_cm"]), "EXFAC": KO[hf["facing"]], "EXAREA": round(hf["area_cm2"]), "EXWA": round(hf["wall_angle_deg"]),
      "EXKIND": "걸림" if ep["hook_kind"] == "incut" else "마찰", "EXKO": ep["dir_ko"], "EXNEED": ep["need_friction_along_wall"],
      "EXBOTH": "".join("| %s | %s | %d° | %.2f | %s |\n" % (p["dir_ko"], KO[ex["faces"][p["hook_face"]]["facing"]], round(p["hook_wall_angle_deg"]), p["need_friction_along_wall"], "당길 수 있음" if p["pull_capable"] else "못 당김 (%s)" % "; ".join(p["why_not"])) for p in ee["pulls"])}
for k, v in RP.items(): doc = doc.replace("@@" + k + "@@", str(v))
assert "@@" not in doc, doc[doc.index("@@"):doc.index("@@") + 40]
open(OUT + "HANDOVER_ADDENDUM_1_edges.md", "w", encoding="utf-8").write(doc)
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT)): z.write(OUT + f, TOP + "/" + f)
print("추가분 zip %.2f MB: %s" % (os.path.getsize(ZIP) / 2**20, [n.split("/")[-1] for n in zipfile.ZipFile(ZIP).namelist()]))
print("모서리 %d개 → 잡을 수 있는 것 %d개 (감아 당기는 방향 %d개: 마찰 %d, 걸림 %d / 맞잡기 %d개) · 못 당기는 이유: %s" % (n_edge, n_grab, n_cap, n_fri, n_inc, n_pin, dict(why2)))
