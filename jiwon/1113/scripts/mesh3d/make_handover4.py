"""4번 벽 전달 폴더(final_wall4)에 인수인계 문서 HANDOVER.md 를 만든다. 사람과 AI 가 이 문서 하나만 읽고 데이터를 쓸 수 있게, 실제 파일 값을 읽어 표를 채운다.
  같이 하는 일: 홀드마다 face_label (face_hold_label.npy 에서 그 홀드의 번호) 을 넣는다 — L50 / R21-3 같은 받은 조각은 번호를 이름에서 알 수 없어서.
사용: python scripts/mesh3d/make_handover4.py      (순서: export_wall4 → apply_grips4 → push_faces → apply_friction4 → make_handover4 → zip_wall4. zip_wall4 가 이 스크립트를 부른다)
"""
import glob, json, os, time
import numpy as np, trimesh

assert os.environ.get("WALL4_DIR") or os.environ.get("WALL4_ALLOW_OVERWRITE") == "1", "WALL4_DIR 없이 돌리면 주하에게 준 final_wall4/ 를 고칩니다. 폴더를 WALL4_DIR 로 주세요."
D = os.environ.get("WALL4_DIR", "out/mesh3d/bkred_1102/final_wall4/"); S = D + "sim_export/"; PID = "1102-01-P2"      # 2판은 build_wall4_v2.py 가 WALL4_DIR, WALL4_TOP 을 주고 부른다
TOPN = os.environ.get("WALL4_TOP", "1102-01_wall4_final"); V2 = TOPN.endswith("_v2")
W = json.load(open(S + "holds_wall_cm.json", encoding="utf-8"))

# ---- face_label: 전체 메시에서 번호별 꼭짓점 평균 ↔ 홀드 조각 메시의 꼭짓점 평균이 같은 것끼리
lab = np.load(D + "face_hold_label.npy"); full = trimesh.load(D + "wall_cm_full.ply", process=False); FV, FF = np.asarray(full.vertices), np.asarray(full.faces)
cen = {int(k): FV[np.unique(FF[lab == k])].mean(0) for k in np.unique(lab) if k != 0}; ks = np.array(list(cen)); C = np.array([cen[k] for k in ks]); fl = {}
for h in W["holds"]:
    c = np.asarray(trimesh.load(D + h["file"], process=False).vertices).mean(0); d = np.linalg.norm(C - c, axis=1); j = int(np.argmin(d)); assert d[j] < 0.05, (h["hold_id"], d[j]); fl[h["hold_id"]] = int(ks[j])
assert len(set(fl.values())) == len(fl) == len(ks), "번호와 홀드가 1:1 로 안 맞음"
for f in [S + "holds_wall_cm.json"] + sorted(glob.glob(S + "problems/*.json")):
    J = json.load(open(f, encoding="utf-8"))
    for h in J["holds"]: h["face_label"] = fl[h["hold_id"]]
    json.dump(J, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

P = json.load(open(S + f"problems/{PID}.json", encoding="utf-8")); w = P["wall"]; pr = P["problem"]; H = P["holds"]; fr = w["friction"]; cm = w["contact_model"]
up = np.array(w["floor_plane"]["normal"], float); off = w["floor_plane"]["offset_cm"]; g = np.array(w["gravity_unit_in_wall_frame"], float)
hgt = lambda x: float(np.array(x) @ up - off); T = sorted((h for h in H if h["role"] == "target"), key=lambda h: -hgt(h["center_cm"]))
KO = dict(front="앞면", up="윗면", left="왼쪽 옆면", right="오른쪽 옆면", down="밑면"); DK = dict(hand="손 전체", finger="손가락 전체", two="두 마디", one="한 마디", half="한 마디 미만")
gang = lambda d: float(np.degrees(np.arccos(np.clip(np.dot(d, g), -1, 1))))
gway = lambda d: "아래로 당김" if gang(d) < 45 else "옆으로 당김" if gang(d) < 135 else "위로 당김(언더컷)"
nm = lambda h: h["hold_id"] + (" (%s)" % h["source_id"] if h.get("source_id") else "")
mb = lambda p: os.path.getsize(D + p) / 2**20
nparts = len(os.listdir(D + "parts")); ng = sum(len(h["grips"]) for h in H); nh = sum(bool(h["grips"]) for h in H); npf = sum(len(h.get("push_faces", [])) for h in H)
tag = lambda h: "시작" if h["hold_id"] in pr["start_hold_ids"] else "탑" if h["hold_id"] in pr["top_hold_ids"] else ""

t_hold = "".join("| %s | %s | %s | %d | %d×%d | %.0f | %d | %s |\n" % (nm(h), tag(h), h["surface"], round(hgt(h["center_cm"])), round(h["width_cm"]), round(h["height_cm"]), h["protrusion_cm"], h["face_label"], h["mesh_detail"]) for h in T)
t_grip = "".join("| %s | %s |\n" % (nm(h), " · ".join("%s(%s) coef %s, %s (중력과 %d°), 턱 %dcm" % (DK[d["depth"]], d["depth"], d["coef"], gway(d["dir"]), round(gang(d["dir"])), round(d["width_cm"])) for d in h["grip_dirs"]) or ("턱 없음 (`no_grip: true`)" if h.get("no_grip") else "아직 안 봄")) for h in T)
t_push = "".join("| %s | %s |\n" % (nm(h), " · ".join("%s %dcm² (기울기 %d°, 벽과 %d°%s)" % (KO[f["facing"]], round(f["area_cm2"]), round(f["tilt_deg"]), round(f["wall_angle_deg"]), ", 필요한 마찰 %.2f" % f["need_friction_down"] if f["need_friction_down"] is not None else "") for f in h["push_faces"])) for h in T)
t_panel = "".join("| %d | %d ~ %d | %+.0f° | %.1f° | %.1f | %d ~ %d | `%s` |\n" % (i, q["x_range_cm"][0], q["x_range_cm"][1], q["overhang_deg"], q["tilt_deg"], q["area_cm2"] / 1e4, q["height_range_cm"][0], q["height_range_cm"][1], q["normal"]) for i, q in enumerate(w["panels"]))
ex = []
for h in T:
    for f in h["push_faces"]:
        nd = f["need_friction_down"]
        if nd is None or nd > 2.0: continue
        r = lambda mu: "버팀, 여유 %.2f" % (1 - nd / mu) if nd <= mu else "미끄러짐"
        ex.append((nd, "| %s | %s %dcm² | %d° | %.2f | %s | %s |\n" % (nm(h), KO[f["facing"]], round(f["area_cm2"]), round(f["tilt_deg"]), nd, r(fr["foot"]["static"]), r(fr["hand"]["static"]))))
t_ex = "".join(x[1] for x in sorted(ex))
e0 = next(h for h in T if h.get("source_id") == "R3"); f0 = next(f for f in e0["push_faces"] if f["facing"] == "up"); h18 = next(h for h in T if h["hold_id"] == "H018")
others = sorted(h["hold_id"] for h in H if h["role"] != "target")

doc = """# 인수인계: 1102암장 01 벽 · 빨강 홀드 문제 (시뮬레이션 입력 데이터)

작성: 지원 · 받는 사람: 주하 (시뮬레이션) · 만든 날: @@DATE@@ · 데이터 이름: "4번 벽" (01 벽의 홀드 모양을 정리한 판)

**이 문서 하나가 기준입니다.** 이 폴더 안의 모든 파일, 모든 필드, 단위, 계산 방법, 값의 근거를 적었습니다. 사람이 읽어도 되고 AI 에게 그대로 넘겨도 됩니다.

> **AI 가 읽을 때 지켜야 할 것**
> 1. 숫자는 이 문서의 예시가 아니라 **JSON 파일 값을 읽어서** 쓴다. 이 문서의 숫자는 만든 날 기준으로 파일에서 뽑아 적은 것이다.
> 2. 길이 단위는 **cm**, 좌표는 **벽 좌표**다. 벽 좌표의 y 축은 **중력 방향이 아니다.** 중력은 반드시 `wall.gravity_unit_in_wall_frame` 을 쓴다 (2장).
> 3. 메시를 trimesh 로 읽을 때 `process=False` 를 꼭 준다. 안 주면 꼭짓점이 합쳐지면서 면 순서가 바뀌어 `face_hold_label.npy` 와 어긋난다.
> 4. 홀드 메시의 **삼각형 감기 방향(법선)을 믿지 않는다.** 받은 3D 조각은 뒤집힌 삼각형이 섞여 있다. 면이 보는 방향이 필요하면 `push_faces[].normal` 을 쓴다 (이미 바로잡은 값).
> 5. 필드가 없을 수 있다. `push_faces`, `push_area_cm2`, `surface` 는 **빨강 문제 홀드 @@NT@@개에만** 있고, `no_grip` 은 해당하는 홀드에만 있다. 나머지 홀드는 `.get()` 으로 읽고 없으면 "정보 없음"으로 처리한다 (0 이나 빈 값으로 가정하지 않는다).
> 6. 계수와 마찰 값은 **전부 임시값**이다. 근거와 신뢰도는 7장에 있다. 값을 고정된 상수로 코드에 옮겨 적지 말고 파일에서 읽는다.
> 7. 이 문서에 없는 내용을 지어내지 않는다. 모르는 것은 8장 "아직 없는 것"에 적혀 있다.

---

## 0. 한눈에

| 항목 | 값 |
|---|---|
| 벽 | 1102암장 01 벽 (검정·빨강 홀드 벽), `wall_id` = `@@WALLID@@` |
| 문제 | 빨강 홀드 문제, `problem_id` = `@@PID@@` |
| 홀드 수 | @@NHOLDS@@개 (target @@NT@@개, notTarget @@NNT@@개) |
| 시작 홀드 / 탑 홀드 | `@@START@@` / `@@TOP@@` |
| 좌표·단위 | 벽 좌표, cm |
| 중력 (벽 좌표 단위 벡터) | `@@GRAV@@` |
| 바닥 | `normal·X = @@OFF@@` 인 평면, normal = `@@UP@@` |
| 당기는 힘 정보 (입구) | 입구 @@NG@@개 / 홀드 @@NH@@개. 사람이 3D 위에서 그음 |
| 누르는 힘 정보 (누르는 면) | 빨강 문제 홀드 @@NT@@개에 면 @@NPF@@개. 메시에서 자동 |
| 벽 판 | @@NPANEL@@장. 메시에서 자동 |
| 마찰 계수 | 발 @@FS@@ / @@FK@@, 손 @@HS@@ / @@HK@@ (정지 / 미끄러지는 중). 논문 값, 임시 |

시뮬이 읽을 파일은 사실상 **`sim_export/problems/@@PID@@.json` 하나**입니다. 벽 정보, 문제 정보, 모든 홀드(이 문제 기준 역할 포함)가 다 들어 있습니다. 메시는 그 JSON 이 가리키는 경로에서 읽습니다.

---

## 1. 폴더 안의 파일

```
1102-01_wall4_final/
├─ HANDOVER.md                      이 문서
├─ wall_cm_full.ply                 벽 + 모든 홀드를 한 파일에 (@@MB_FULL@@ MB, 삼각형 @@NFACE@@개)
├─ face_hold_label.npy              wall_cm_full.ply 의 면마다 홀드 번호. int32, 길이 = 면 수. 0 = 벽
├─ check_roles.png                  확인 그림: 정면에서 본 벽, 빨강 = target
├─ check_push_faces.jpg             확인 그림: 빨강 문제 홀드의 누르는 면 (색 = 면이 보는 쪽)
├─ parts/
│  ├─ wall.ply                      벽만 (평평한 판 @@NPANEL@@장, 삼각형 @@NTW@@개)
│  └─ <hold_id>.ply                 홀드 하나당 메시 하나 (@@NHOLDS@@개). 예: H018.ply, L50.ply, R21-3.ply
└─ sim_export/
   ├─ problems/@@PID@@.json     ★ 메인. { problem, wall, holds[] } — holds 에 이 문제 기준 role 이 붙어 있음
   ├─ holds_wall_cm.json            { wall, holds[] } — 위와 같은 내용에서 role 만 없는 것 (문제와 상관없는 공통 정보)
   └─ problems.json                 { problems: [problem] } — 문제 목록 (지금은 빨강 하나)
```

- `problems/@@PID@@.json` 과 `holds_wall_cm.json` 의 `wall` 과 `holds` 는 같은 값입니다. 차이는 앞의 것에만 `problem` 과 홀드의 `role` 이 있다는 것뿐입니다.
- 이 폴더에 **없는 것**: 충돌용 메시, 장면 파일(MJCF 등), 사람 모델, 사진 카메라 정보. 다른 문제(검정·파랑·보라)도 없습니다.

---

## 2. 좌표·단위·중력·바닥

| 항목 | 규칙 |
|---|---|
| 길이 | cm. m 로 쓰려면 100 으로 나눔 |
| 좌표계 | 오른손 좌표. **x** = 벽을 정면에서 볼 때 오른쪽, **y** = 주 벽판을 따라 위쪽 (중력 반대 **아님**), **z** = 벽 밖(등반가 쪽) |
| 원점 | x·y 는 벽 가운데쯤, z = 0 은 주 벽판(오른쪽 판). 바닥은 y = 0 이 아님 |
| 중력 | `wall.gravity_unit_in_wall_frame` = `@@GRAV@@` (단위 벡터). 가속도 = 9.81 × 이 벡터 (m/s²) |
| 위쪽 | `wall.floor_plane.normal` = `@@UP@@` (= −중력) |
| 바닥 | 매트 윗면. `normal·X = offset_cm` (`offset_cm` = @@OFF@@) |
| 바닥에서 높이 | `height_cm(X) = normal·X − offset_cm` |
| `wall.floor_y_cm` | 이 벽에서는 `null`. y 가 수직이 아니라 값 하나로 못 씀 → `floor_plane` 을 쓸 것 |

왜 중력이 −y 가 아닌가: 이 벽은 큰 판 두 장이 서로 다른 각도로 서 있습니다. 좌표의 z = 0 판(오른쪽)은 약 10° 오버행, 왼쪽 큰 판은 약 23° 오버행이고, 좌표가 좌우로도 약 4° 기울어 있습니다. 중력 방향은 원본 3D 에 찍힌 바닥 매트 면의 법선에서 구했고, LiDAR 로 잰 벽판 각도와 1° 안으로 맞습니다.

### z 가 위인 좌표(시뮬 좌표)로 바꾸기

MuJoCo 처럼 z 가 위, 바닥이 z = 0 인 좌표로 옮기는 방법입니다. 방향 벡터(`normal`, `dir`, `push_dir`)는 회전만, 점은 회전 + 이동을 적용합니다.

```python
import json, numpy as np
D = "1102-01_wall4_final/"                      # 압축을 푼 폴더
J = json.load(open(D + "sim_export/problems/@@PID@@.json", encoding="utf-8"))
wall = J["wall"]; fp = wall["floor_plane"]
up = np.array(fp["normal"], float); up /= np.linalg.norm(up)            # 위쪽 (벽 좌표)
ex = np.array([1.0, 0, 0]); ex -= (ex @ up) * up; ex /= np.linalg.norm(ex)   # 수평인 오른쪽
ey = np.cross(up, ex)                                                    # 수평, 벽 안쪽을 향함
R = np.stack([ex, ey, up])                                               # 벽 좌표 → 시뮬 좌표 회전 (행 = 새 축)

def to_sim_point(X_cm):   # 점: cm(벽 좌표) → m(시뮬 좌표). 바닥이 z = 0
    X = np.asarray(X_cm, float) @ R.T
    X[..., 2] -= fp["offset_cm"]
    return X / 100.0

def to_sim_dir(d):        # 방향 벡터: 회전만
    return np.asarray(d, float) @ R.T

g_sim = to_sim_dir(wall["gravity_unit_in_wall_frame"]) * 9.81          # 거의 [0, 0, -9.81]
print("중력(시뮬 좌표):", g_sim.round(3))
```

이 좌표에서는 x = 오른쪽, y = 벽 안쪽, z = 위입니다. 등반가는 y 가 작은 쪽에 서서 +y 를 봅니다.

---

## 3. 읽는 순서 (바로 쓰는 예)

```python
import numpy as np, trimesh
problem, holds = J["problem"], J["holds"]
targets = [h for h in holds if h["role"] == "target"]            # 이 문제에서 잡아도 되는 홀드
others  = [h for h in holds if h["role"] == "notTarget"]         # 잡으면 안 되지만 몸·발이 닿을 수 있는 물체
print(problem["name"], "target", len(targets), "notTarget", len(others), "시작", problem["start_hold_ids"], "탑", problem["top_hold_ids"])

def height_cm(X):                                                # 바닥에서 높이
    return float(np.asarray(X, float) @ np.array(fp["normal"]) - fp["offset_cm"])
for h in sorted(targets, key=lambda h: height_cm(h["center_cm"])):
    print(h["hold_id"], h["source_id"], "높이 %.0fcm" % height_cm(h["center_cm"]), "입구", len(h["grips"]), "누르는 면", len(h.get("push_faces", [])))

wall_mesh = trimesh.load(D + wall["mesh_wall"], process=False)                         # 벽만
hold_mesh = {h["hold_id"]: trimesh.load(D + h["file"], process=False) for h in holds}  # 홀드별 (단위 cm, 벽 좌표)

# 전체 메시의 면 → 어느 홀드인지
full = trimesh.load(D + wall["mesh_full"], process=False)        # process=False 필수
label = np.load(D + wall["face_hold_label"])                     # int32, 길이 = len(full.faces), 0 = 벽
by_label = {h["face_label"]: h["hold_id"] for h in holds}        # 번호 → hold_id
assert len(label) == len(full.faces)
face_i = 1000000                                                 # 아무 면 하나
print("면", face_i, "→", by_label.get(int(label[face_i]), "벽"))
```

---

## 4. JSON 필드 전체

표의 "누가" 칸: **자동** = 메시·복원에서 계산, **사람** = 사람이 지정, **논문** = 문헌 값, **가정** = 근거 없이 정한 값.

### 4-1. `problem` (문제)

| 필드 | 타입 | 뜻 | 지금 값 | 누가 |
|---|---|---|---|---|
| `problem_id` | string | 문제 ID (= wall_id + "-P" + 번호) | `@@PID@@` | |
| `name` | string | 문제 이름 | @@PNAME@@ | 사람 |
| `gym` | string | 암장 | @@GYM@@ | |
| `wall_id` | string | 벽 ID | `@@WALLID@@` | |
| `colors` | string[] | 문제 홀드 색 | `@@PCOL@@` | 사람 |
| `display_color` | string | 화면 표시용 색 (#rrggbb). 시뮬에는 안 써도 됨 | `@@PDISP@@` | |
| `grade` | string \\| null | 난이도 | `null` (안 정함) | |
| `target_hold_ids` | string[] | 이 문제의 홀드 (hold_id 목록) | @@NT@@개 | 사람 |
| `start_hold_ids` | string[] | 시작 홀드 | `@@START@@` | 사람 |
| `top_hold_ids` | string[] | 탑(끝) 홀드 | `@@TOP@@` | 사람 |
| `note` | string | 사람이 읽는 메모 | | |

### 4-2. `wall` (벽)

| 필드 | 타입 | 뜻 | 누가 |
|---|---|---|---|
| `wall_id`, `gym`, `name` | string | 벽 ID, 암장, 벽 이름 | |
| `units` | "cm" | 길이 단위 | |
| `frame` | string | 좌표계 설명 (사람이 읽는 용) | |
| `gravity_unit_in_wall_frame` | [x, y, z] | 중력 방향 단위 벡터 (벽 좌표) | 자동 (바닥 매트 면) |
| `gravity_note` | string | 중력을 어떻게 구했는지 | |
| `floor_plane` | { normal: [x,y,z], offset_cm: number, note } | 바닥 평면. 높이 = normal·X − offset_cm | 자동 |
| `floor_y_cm` | null | 이 벽에서는 쓰지 않음 | |
| `mesh_full` | string | 전체 메시 경로 (이 폴더 기준) = `wall_cm_full.ply` | |
| `mesh_wall` | string | 벽 메시 경로 = `parts/wall.ply` | |
| `face_hold_label` | string | 면 번호 파일 경로 = `face_hold_label.npy` | |
| `n_holds` | number | 홀드 수 (@@NHOLDS@@) | |
| `problem_ids` | string[] | 이 폴더에 든 문제 (`@@PID@@` 하나) | |
| `n_tris_wall`, `n_tris_holds` | number | 벽 / 홀드 삼각형 수 (@@NTW@@ / @@NTH@@) | |
| `mesh_note`, `source` | string | 메시 설명, 만든 출처 | |
| `surface` | "wall" | 닿는 면의 종류 표시 | |
| `panels` | WallPanel[] | 벽 판마다 방향·넓이·기울기 (4-6) | 자동 |
| `friction` | Friction | 마찰 계수 표 (4-7) | 논문 / 가정 |
| `contact_model` | ContactModel | 기울기·면적을 마찰과 엮는 방식 (4-7) | |

### 4-3. `holds[]` (홀드)

모든 홀드에 있는 필드:

| 필드 | 타입 | 뜻 | 누가 |
|---|---|---|---|
| `hold_id` | string | 홀드 ID. 벽 안에서만 유일. `H###` = 우리 번호, `L##` / `R##` (뒤에 `-n` 이 붙기도 함) = 번호 없는 받은 3D 조각 (왼쪽 벽 / 오른쪽 벽). 4-3-1 | |
| `role` | "target" \\| "notTarget" | 이 문제 기준 역할. target = 잡아도 되는 홀드. **`problems/*.json` 에만 있음** | 사람 |
| `problem_ids` | string[] | 이 홀드가 target 인 문제들. **이 폴더에 없는 문제 ID(P1, P3 등)가 들어 있을 수 있음** → 역할은 `role` 로 판단할 것 | 사람 |
| `source_id` | string \\| null | 사람이 붙인 이름 (R1~R9 = 빨강, K# = 검정). 없으면 null | 사람 |
| `color` | string | 홀드 색 이름 (red, black, gray, yellow, green, purple, blue, mint, white, pink, orange) | 자동 + 사람 |
| `is_volume` | boolean | 크기로 자동 분류한 볼륨 여부. **빨강 홀드에서는 믿지 말 것** (R2·R3·R7 이 볼륨으로 잘못 들어 있음) → `surface` 를 쓸 것 | 자동 |
| `file` | string | 홀드 메시 경로 (이 폴더 기준). 예: `parts/H018.ply` | |
| `face_label` | number | `face_hold_label.npy` 에서 이 홀드의 번호 | 자동 |
| `center_cm` | [x, y, z] | 홀드 꼭짓점 평균 | 자동 |
| `bbox_min_cm`, `bbox_max_cm` | [x, y, z] | 축 정렬 상자 (벽 좌표) | 자동 |
| `width_cm`, `height_cm` | number | 주변 벽면을 따라 잰 가로·세로 | 자동 |
| `protrusion_cm` | number | 주변 벽면에서 가장 많이 나온 높이 | 자동 |
| `wall_normal` | [x, y, z] | 홀드 주변 벽면의 법선 (단위 벡터, 벽 밖 방향) | 자동 |
| `wall_point_cm` | [x, y, z] | 홀드 주변 벽면 위의 한 점 (`wall_normal` 과 함께 그 자리의 벽 평면) | 자동 |
| `n_tris` | number | 홀드 메시 삼각형 수 | |
| `mesh_detail` | "received3d" \\| "modeled" \\| "relief" | 홀드 모양의 출처: 받은 3D(Tripo) / 사진 보고 새로 만든 모양 / 우리 3D 복원 | |
| `shape_source` | string | 위를 사람이 읽는 말로 | |
| `note` | string \\| null | 메모 | |
| `hold_type` | string \\| null | 예전 홀드 종류 라벨. **쓰지 않음.** @@HTYPE@@ 말고는 모두 null | |
| `outline_cm` | null | **모두 null** (쓰지 않음) | |
| `grips` | Grip[] | 사람이 그은 입구 (4-4). 없으면 `[]` | 사람 |
| `grip_dirs` | GripDir[] | 당기는 힘 계수 (4-4). 없으면 `[]` | 사람 + 계수표 |

일부 홀드에만 있는 필드:

| 필드 | 있는 홀드 | 타입 | 뜻 | 누가 |
|---|---|---|---|---|
| `push_faces` | 빨강 문제 홀드 @@NT@@개 | PushFace[] | 누르는 면 (4-5) | 자동 |
| `push_area_cm2` | 빨강 문제 홀드 @@NT@@개 | number | 누를 수 있는 겉면 넓이 합 (벽에 붙은 뒷면 제외) | 자동 |
| `surface` | 빨강 문제 홀드 @@NT@@개 | "hold" \\| "volume" | 닿는 면의 종류. 사람이 사진으로 확인한 값 | 사람 |
| `no_grip` | 해당 홀드만 (@@NOGRIP@@) | true | 사람이 보고 "걸리는 턱 없음"이라고 표시 | 사람 |
| `push_note` | 해당 홀드만 (지금은 없음) | string | 메시의 면 방향이 불확실할 때 붙는 경고 | 자동 |

`grips` 가 `[]` 일 때의 해석:
- `no_grip: true` 가 있으면 → 사람이 확인했고 걸리는 턱이 **없다** (눌러서 쓰는 홀드).
- `no_grip` 이 없으면 → **아직 안 본 홀드**다 (턱이 없다는 뜻이 아님). notTarget 홀드 @@NNT@@개가 전부 여기에 해당.

#### 4-3-1. hold_id 와 번호

- `H018` 처럼 `H` + 숫자면 `face_label` = 그 숫자 (H018 → 18, H1003 → 1003).
- `L50`, `R21-3` 같은 조각은 이름에서 번호를 알 수 없다 → **반드시 `face_label` 필드를 읽는다.**
- notTarget 홀드 ID 목록 (@@NNT@@개): @@OTHERS@@

### 4-4. 입구: `Grip`, `GripDir` (당기는 힘)

입구 = 손가락이 걸려 들어가는 턱. 사람이 3D 화면에서 홀드를 보며 턱을 따라 선을 긋고, 깊이를 5단계 중에서 골랐습니다. 한 홀드에 여러 개일 수 있습니다.

`grips[i]` (사람이 그은 그대로):

| 필드 | 타입 | 뜻 |
|---|---|---|
| `a_cm`, `b_cm` | [x, y, z] | 턱을 따라 그은 선의 두 끝 (벽 좌표 cm) |
| `dir` | [x, y, z] | 당기는 방향 = 손가락이 들어가는 방향 = 손이 홀드에 거는 힘의 방향 (단위 벡터). 홀드 겉면 위에서 선에 수직 |
| `depth` | "hand" \\| "finger" \\| "two" \\| "one" \\| "half" | 걸리는 깊이 (깊은 것부터) |
| `depth_ko` | string | 손 전체 / 손가락 전체 / 두 마디 / 한 마디 / 한 마디 미만 |
| `width_cm` | number | 턱의 길이 (= a 와 b 사이 거리). 손·손가락이 몇 개 들어가는지 가늠 |

`grip_dirs[i]` (시뮬이 쓰는 값. `grips[i]` 와 같은 순서, 1:1):

| 필드 | 타입 | 뜻 |
|---|---|---|
| `dir` | [x, y, z] | 위 `dir` 과 같음 |
| `coef` | number | 그 방향으로 당길 때 버티는 정도 0~1 (깊이 단계별 값) |
| `kind` | "pull" | 항상 "pull" |
| `depth` | 위와 같음 | |
| `width_cm` | number | 위와 같음 |

깊이별 `coef` (임시값, 실측 전): 손 전체 `hand` 1.0 · 손가락 전체 `finger` 0.9 · 두 마디 `two` 0.75 · 한 마디 `one` 0.5 · 한 마디 미만 `half` 0.3

`dir` 읽는 법: 중력과의 각이 작으면(0° 쪽) 위 턱을 아래로 당기는 것, 90° 근처면 옆 턱, 180° 쪽이면 언더컷(위로 당김)입니다.

### 4-5. 누르는 면: `PushFace` (누르는 힘의 모양 정보)

홀드 메시의 겉면을 **보는 방향이 비슷한 면끼리(30° 안)** 묶은 것입니다. 사람 손이 안 들어갔고, 마찰 계수도 안 들어 있습니다. 벽에 붙은 뒷면은 뺐습니다. 넓이가 큰 순서로 2~6개.

| 필드 | 타입 | 뜻 |
|---|---|---|
| `facing` | "front" \\| "up" \\| "left" \\| "right" \\| "down" | 면이 보는 쪽 (모든 홀드에 같은 기준). 앞면 / 윗면 / 왼쪽 옆면 / 오른쪽 옆면 / 밑면 |
| `normal` | [x, y, z] | 면이 보는 방향 (단위 벡터, 넓이로 가중한 평균) |
| `push_dir` | [x, y, z] | 누르는 방향 = −normal (손바닥·발이 홀드에 거는 힘) |
| `area_cm2` | number | 넓이 |
| `tilt_deg` | number | **중력 기준** 기울기: normal 과 위쪽의 각. 0 = 위를 보는 평평한 면, 90 = 수직으로 선 면, 90 넘으면 아래를 봄 |
| `wall_angle_deg` | number | **벽 기준**: normal 과 `wall_normal` 의 각. 0 = 벽과 나란한 앞면, 90 = 벽에서 솟은 옆·윗면 |
| `need_friction_down` | number \\| null | 똑바로 아래(중력 방향)로 누를 때 필요한 마찰 = tan(tilt_deg). 디딜 수 없는 면(85° 넘음)은 null |
| `spread_deg` | number | 면 안에서 방향이 흩어진 정도. 작으면 평평, 크면 둥근 면 |
| `center_cm` | [x, y, z] | 면의 가운데 |
| `long_cm`, `short_cm` | number | 면의 긴 쪽·짧은 쪽 크기 |

`facing` 규칙: `wall_angle_deg` < 45 → front. 아니면 `tilt_deg` < 60 → up, `tilt_deg` > 120 → down, 그 사이면 벽을 정면에서 볼 때 왼쪽을 보면 left, 오른쪽이면 right.

벽이 오버행이라 벽과 나란한 앞면의 `tilt_deg` 는 90 이 아니라 100~135 로 나옵니다.

### 4-6. 벽 판: `WallPanel`

벽 메시에서 법선이 8° 안인 면끼리 묶은 판입니다. 손이나 발을 벽에 붙일 때 쓰는 면입니다.

| 필드 | 타입 | 뜻 |
|---|---|---|
| `normal`, `push_dir` | [x, y, z] | 판이 보는 방향, 누르는 방향(= −normal) |
| `area_cm2` | number | 넓이 |
| `tilt_deg` | number | 중력 기준 기울기 (PushFace 와 같은 뜻) |
| `overhang_deg` | number | tilt_deg − 90. 양수 = 오버행, 0 = 수직, 음수 = 슬랩 |
| `need_friction_down` | null | 벽 판은 모두 85° 를 넘어 null |
| `center_cm` | [x, y, z] | 판의 가운데 |
| `x_range_cm` | [min, max] | 판이 차지하는 x 범위 |
| `height_range_cm` | [min, max] | 바닥에서 높이 범위 |

지금 값:

| # | x 범위 (cm) | 오버행 | tilt | 넓이 (m²) | 바닥에서 높이 (cm) | normal |
|---|---|---|---|---|---|---|
@@T_PANEL@@
### 4-7. 마찰: `Friction`, `ContactModel`

`wall.friction`:

| 필드 | 값 | 뜻 |
|---|---|---|
| `foot.static` / `foot.kinetic` | @@FS@@ / @@FK@@ | 신발 고무의 정지 마찰 / 미끄러지는 중 마찰 |
| `hand.static` / `hand.kinetic` | @@HS@@ / @@HK@@ | 손의 정지 마찰 / 미끄러지는 중 마찰 |
| `by_surface` | null | 홀드·볼륨·벽을 따로 잰 값이 생기면 여기에 넣을 자리. 지금은 null = **모든 면에 위 값을 똑같이 씀** |
| `basis` | object | 값마다 근거 (사람이 읽는 글) |
| `note` | string | 메모 |

`wall.contact_model`:

| 필드 | 값 | 뜻 |
|---|---|---|
| `slope`, `slope_down`, `area`, `pull` | string | 계산 방식 설명 (5장과 같은 내용) |
| `foot_area_ref_cm2` | @@FAR@@ | 면적 요인의 기준 넓이 (발) |
| `hand_area_ref_cm2` | @@HAR@@ | 면적 요인의 기준 넓이 (손) |
| `area_basis` | string | 기준 넓이의 근거 |

---

## 5. 버티는 정도 계산하는 법

당기는 힘과 누르는 힘을 따로 봅니다.

### 5-1. 당기는 힘 (턱에 손가락을 걸 때)

- 홀드의 `grip_dirs` 를 봅니다. 각 항목은 "이 방향(`dir`)으로 당기면 `coef` 만큼 버틴다"는 뜻입니다.
- 실제로 당기는 방향이 `dir` 에서 벗어날 때 어떻게 줄일지는 정해 두지 않았습니다. (제안: 두 방향 사이 각이 커질수록 줄이고, 90° 를 넘으면 0.)
- 마찰은 쓰지 않습니다.
- `grip_dirs` 가 비어 있고 `no_grip` 이 true 면 당겨서는 못 쓰는 홀드입니다.

### 5-2. 누르는 힘 (손바닥으로 누르거나 발로 디딜 때)

세 가지를 따로 두고 엮습니다. **마찰 계수는 재질이 가진 값으로만 두고, 기울기와 면적은 계수에 넣지 않습니다.**

| 층 | 뜻 | 식 | 값이 오는 곳 |
|---|---|---|---|
| 마찰 계수 μ | 재질이 가진 마찰 | 손이면 `friction.hand.static`, 발이면 `friction.foot.static` | `wall.friction` |
| 기울기 | 그 방향으로 누를 때 필요한 마찰 | `need = tan θ`, θ = 누르는 힘의 방향 F 와 면의 `push_dir` 사이 각 | `push_faces[].push_dir` + 시뮬이 정한 F |
| 면적 | 손·발이 그 면에 다 올라가는지 | `area_factor = min(1, area_cm2 / 기준 넓이)` | `push_faces[].area_cm2`, `contact_model` |

판정과 점수:
- `need ≤ μ` 이면 안 미끄러짐. `need > μ` 이면 미끄러짐.
- 여유(0~1) = `1 − need / μ` (0 아래는 0 으로).
- 점수가 필요하면 `여유 × area_factor`.
- θ ≥ 90° 면 그 면을 그 방향으로는 누를 수 없음.

```python
def push_support(face, F, limb, wall):
    # face = push_faces 의 한 항목 또는 wall.panels 의 한 항목, F = 누르는 힘의 방향(벽 좌표), limb = "hand" | "foot"
    F = np.asarray(F, float); F /= np.linalg.norm(F)
    mu = wall["friction"][limb]["static"]
    cos_t = float(F @ np.array(face["push_dir"]))
    if cos_t <= 1e-6:
        return dict(ok=False, need=None, margin=0.0, area_factor=0.0, score=0.0)     # 면 뒤쪽으로는 못 누름
    need = float(np.sqrt(max(0.0, 1 - cos_t ** 2)) / cos_t)                           # tan θ
    ref = wall["contact_model"]["%s_area_ref_cm2" % limb]
    area_factor = min(1.0, face["area_cm2"] / ref)
    margin = max(0.0, 1 - need / mu)
    return dict(ok=need <= mu, need=round(need, 3), margin=round(margin, 3), area_factor=round(area_factor, 3), score=round(margin * area_factor, 3))

g = np.array(wall["gravity_unit_in_wall_frame"])               # 똑바로 아래로 누르는 경우
h = next(x for x in holds if x["source_id"] == "@@E0S@@"); f = next(x for x in h["push_faces"] if x["facing"] == "up")
print("@@E0S@@ 윗면, 발:", push_support(f, g, "foot", wall))
print("@@E0S@@ 윗면, 손:", push_support(f, g, "hand", wall))
```

위 코드를 지금 파일로 돌린 값: @@E0S@@ 윗면은 넓이 @@E0A@@cm², 기울기 @@E0T@@°, 필요한 마찰 @@E0N@@ → 발(@@FS@@)은 버팀(여유 @@E0M@@), 손(@@HS@@)은 @@E0H@@.

똑바로 아래로 누르는 경우만 미리 계산해 둔 것이 `need_friction_down` 입니다. **실제 누르는 방향은 자세에 따라 달라지므로** 시뮬에서 힘 방향이 정해진 뒤 위 식으로 계산하세요.

### 5-3. 닿는 면의 종류 (홀드 / 볼륨 / 벽)

- 마찰 값은 **셋이 같습니다.** 홀드·볼륨·벽을 따로 잰 자료가 없어서입니다.
- 대신 표시는 붙여 두었습니다: 홀드의 `surface` ("hold" | "volume"), `wall.surface` ("wall"). 나중에 값이 생기면 `friction.by_surface` 에 넣고 이 표시로 골라 쓰면 됩니다.
- 모양 정보는 다릅니다: 홀드·볼륨은 `push_faces` (면 여러 개), 벽은 `wall.panels` (판 @@NPANEL@@장).
- 빨강 문제에서 볼륨은 @@VOLS@@ 입니다. 둘 다 각진 큰 볼륨이고 걸리는 턱이 없어(`no_grip`) 누르는 면만으로 씁니다.

---

## 6. 빨강 문제 홀드 (target @@NT@@개)

위에서 아래 순서입니다.

| 홀드 | 역할 | surface | 바닥에서 높이 (cm) | 가로×세로 (cm) | 돌출 (cm) | face_label | 모양 출처 |
|---|---|---|---|---|---|---|---|
@@T_HOLD@@
### 입구 (당기는 힘)

| 홀드 | 입구 |
|---|---|
@@T_GRIP@@
### 누르는 면 (넓이 큰 순)

| 홀드 | 누르는 면 |
|---|---|
@@T_PUSH@@
### 똑바로 아래로 누를 때의 예 (필요한 마찰 2.0 아래인 면만)

| 홀드 | 면 | 기울기 | 필요한 마찰 | 발 (@@FS@@) | 손 (@@HS@@) |
|---|---|---|---|---|---|
@@T_EX@@
나머지 홀드(@@NOEX@@)는 똑바로 아래로 디딜 수 있는 면이 없습니다. 이 표는 계산 방식을 보여 주는 예시이고, 누르는 방향이 달라지면 결과도 달라집니다.

---

## 7. 값의 근거와 믿을 만한 정도

| 값 | 어떻게 정했나 | 믿을 만한 정도 |
|---|---|---|
| 홀드 위치·크기 | 사진 3D 복원 + 받은 3D 조각을 사람이 맞춤 | 위치 오차 수 cm. 받은 3D 조각을 손으로 옮긴 홀드는 더 클 수 있음 |
| 중력 방향 | 바닥 매트 면의 법선 | 약 ±1.5°. LiDAR 벽판 각도(10.8°, 23.0°)와 1° 안으로 맞음 |
| 바닥 높이 | 같은 매트 면 | 약 ±2cm |
| target / 시작 / 탑 | 사람이 지정 | 확정 |
| 입구 위치·방향 | 사람이 3D 위에서 선을 그음. 방향은 겉면에서 선에 수직 | 사람 판단 |
| 입구 깊이 | 사람이 5단계 중 고름 | 사람 판단 |
| 깊이별 `coef` (1.0 / 0.9 / 0.75 / 0.5 / 0.3) | 정한 값 | **임시. 근거 없음.** 실측 전 |
| 누르는 면 (방향·넓이·기울기) | 메시에서 자동. 묶는 각 30°, 넓이 4% 미만은 버림 | 메시 모양만큼 정확. 기준 각도는 정한 값 |
| `facing` 경계 (45°, 60°, 120°) | 정한 값 | 분류용 |
| 벽 판 | 메시에서 자동 | 오버행 값은 LiDAR 와 맞음 |
| 발 마찰 @@FS@@ / @@FK@@ | Elkington 외 2024, Sports Engineering 27:30, 표 6. 클라이밍화 고무 5종 × 화강암, 누르는 힘 30N·60N. 정지 0.97~1.21, 미끄러지는 중 0.76~1.14 의 평균 | 논문 값. 다만 **인공 홀드가 아니라 화강암 위**에서 잰 것 |
| 손 정지 마찰 @@HS@@ | Fuss 외 2020, Frontiers in Psychology. 표면 14종 × 22명, 등반 중 실제로 쓴 값 0.53~0.84 의 가운데 | 논문 값. 미끄러지기 직전 한계가 아니라 **실제로 쓴 값**이라 한계보다 낮을 수 있음 |
| 손 미끄러지는 중 마찰 @@HK@@ | 고무의 정지 대 미끄러지는 중 비율(0.85)을 손에 적용 | **가정. 근거 없음** |
| 발 기준 넓이 @@FAR@@cm² | Elkington 외 2024 의 어림 (75kg 등반가의 신발 접촉 넓이 10~20cm²) 의 가운데 | 논문의 어림값 |
| 손 기준 넓이 @@HAR@@cm² | 손바닥 크기로 정함 | **가정. 근거 없음** |

마찰에서 뺀 변수: 초크, 습도, 온도, 고무 종류, 누르는 힘의 크기. 신발 고무는 누르는 압력을 2배로 해도 평균 마찰이 같았습니다 (Elkington 외 2024). 홀드 표면 질감은 나중에 홀드별로 곱하는 값(`friction_scale`)으로 추가할 예정이고, 지금은 없습니다.

참고 문헌:
- Elkington 외 2024, "Sticky feet: a tribological study of climbing shoe rubber", Sports Engineering 27:30, doi 10.1007/s12283-024-00474-4
- Fuss, Weizman, Niegl & Tan 2020, "Climbers' Perception of Hold Surface Properties: Roughness Versus Slip Resistance", Frontiers in Psychology, doi 10.3389/fpsyg.2020.00252
- Fuss, Burr, Weizman & Niegl 2013, Procedia Engineering, doi 10.1016/j.proeng.2013.07.045 (둥근 홀드에서 당기기 → 누르기로 바뀌는 면 기울기 약 34° / 22°)

---

## 8. 주의할 점과 아직 없는 것

메시:
- 홀드 메시는 **겉면만 있는 열린 메시**입니다. 벽에 붙은 뒷면이 없어 닫힌 부피가 아닙니다.
- 홀드와 벽은 **이어져 있지 않고 겹쳐 있습니다.** 벽 속에 묻힌 부분은 잘라 냈습니다.
- 홀드 삼각형이 약 @@NTH_MAN@@만 개로 많습니다 (받은 3D 가 촘촘함). 충돌 계산에는 줄이거나 볼록 조각으로 바꿔 써야 합니다.
- 받은 3D 조각은 삼각형 감기 방향이 섞여 있습니다. 법선이 필요하면 `push_faces` 를 쓰거나 직접 바로잡으세요.
- PLY 꼭짓점 속성: `x y z` (double, cm), `nx ny nz` (double), `red green blue` (uchar). 면은 삼각형.
- `wall_cm_full.ply` = `parts/wall.ply` + 모든 홀드 메시를 이어 붙인 것입니다. 앞쪽 @@NTW@@개 면이 벽(번호 0)입니다.

데이터:
- **빨강 문제만** 있습니다. 같은 벽의 검정·파랑·보라 문제는 이 폴더에 없습니다.
- notTarget 홀드 @@NNT@@개에는 입구도 누르는 면도 없습니다 (아직 안 봄). 몸이 닿는 물체로만 쓰세요.
- `is_volume` 은 크기로 자동 분류한 값이라 틀린 것이 있습니다. 빨강 홀드는 `surface` 를 쓰세요.
- `problem_ids` 에는 이 폴더에 없는 문제 ID 가 섞여 있습니다. 역할은 `role` 로 판단하세요.
- `outline_cm` 은 모두 null 이고, `hold_type` 은 @@HTYPE@@ 말고는 null 입니다. 둘 다 쓰지 않는 필드입니다.

아직 없는 것:
- 충돌용 메시, 장면 파일, 사람 모델
- 홀드·볼륨·벽을 나눈 마찰 값 (암장에서 직접 재야 함)
- 홀드 표면 질감에 따른 마찰 보정
- 당기는 방향이 `dir` 에서 벗어날 때 줄이는 규칙
- 실제 등반 영상과 견준 검증

---

## 9. 용어

| 말 | 뜻 |
|---|---|
| target | 이 문제에서 잡아도 되는 홀드 |
| notTarget | 이 문제에서 잡으면 안 되는 홀드. 지우지 않고 다 넣음 (몸·발이 닿을 수 있는 물체) |
| 입구 (grip) | 손가락이 걸려 들어가는 턱. 당기는 힘 |
| 누르는 면 (push face) | 손바닥으로 누르거나 발로 디디는 겉면 |
| 벽 판 (panel) | 평평한 벽 한 장 |
| 4번 벽 | 01 벽의 홀드 모양을 받은 3D(Tripo)·우리 3D·새로 만든 모양 가운데 사람이 골라 정리한 판. 벽 번호가 아님 |
| 받은 3D | Tripo 로 만든 홀드 모양 조각 |
| 볼륨 | 벽에 붙인 큰 덩어리 구조물. 그 위에 홀드가 붙기도 함 |

## 10. 다시 만드는 순서 (지원 쪽 참고)

`scripts/mesh3d/` 의 `export_wall4.py` → `apply_grips4.py` → `push_faces.py` → `apply_friction4.py` → `zip_wall4.py` (마지막이 `make_handover4.py` 를 불러 이 문서를 다시 만듦)
"""
R = {
    "DATE": time.strftime("%Y-%m-%d"), "WALLID": w["wall_id"], "PID": PID, "NHOLDS": len(H), "NT": len(T), "NNT": len(H) - len(T), "START": json.dumps(pr["start_hold_ids"]), "TOP": json.dumps(pr["top_hold_ids"]),
    "GRAV": json.dumps(w["gravity_unit_in_wall_frame"]), "UP": json.dumps(w["floor_plane"]["normal"]), "OFF": off, "NG": ng, "NH": nh, "NPF": npf, "NPANEL": len(w["panels"]),
    "FS": fr["foot"]["static"], "FK": fr["foot"]["kinetic"], "HS": fr["hand"]["static"], "HK": fr["hand"]["kinetic"], "FAR": cm["foot_area_ref_cm2"], "HAR": cm["hand_area_ref_cm2"],
    "MB_FULL": "%.0f" % mb("wall_cm_full.ply"), "NFACE": "{:,}".format(len(lab)), "NTW": "{:,}".format(w["n_tris_wall"]), "NTH": "{:,}".format(w["n_tris_holds"]), "NTH_MAN": round(w["n_tris_holds"] / 1e4),
    "PNAME": pr["name"], "GYM": pr["gym"], "PCOL": json.dumps(pr["colors"]), "PDISP": pr.get("display_color"), "NOGRIP": ", ".join(nm(h) for h in H if h.get("no_grip")), "OTHERS": ", ".join(others),
    "T_PANEL": t_panel, "T_HOLD": t_hold, "T_GRIP": t_grip, "T_PUSH": t_push, "T_EX": t_ex, "VOLS": ", ".join(nm(h) for h in T if h["surface"] == "volume"),
    "E0S": e0["source_id"], "E0A": round(f0["area_cm2"]), "E0T": round(f0["tilt_deg"]), "E0N": f0["need_friction_down"], "E0M": "%.2f" % (1 - f0["need_friction_down"] / fr["foot"]["static"]),
    "E0H": "버팀" if f0["need_friction_down"] <= fr["hand"]["static"] else "미끄러짐",
    "NOEX": ", ".join((h.get("source_id") or h["hold_id"]) for h in T if not any(f["need_friction_down"] is not None and f["need_friction_down"] <= 2.0 for f in h["push_faces"])),
    "HTYPE": ", ".join('%s("%s")' % (h["hold_id"], h["hold_type"]) for h in H if h["hold_type"] is not None) or "어느 홀드도",
}
assert all(h["outline_cm"] is None for h in H), "outline_cm 이 들어 있는 홀드가 있음 → 문서 설명을 고칠 것"
for k, v in R.items(): doc = doc.replace("@@" + k + "@@", str(v))
assert "@@" not in doc, doc[doc.index("@@"):doc.index("@@") + 40]
if V2:      # 2판: 홀드를 벽 위로 올라온 부분만으로 다시 만든 통합본. 처음 판과 달라진 설명만 바꿔 끼운다
    def sub(a, b):
        global doc
        assert doc.count(a) == 1, (doc.count(a), a[:50]); doc = doc.replace(a, b)
    cut = [h["cut_below_wall_ratio"] for h in H]
    sub('**이 문서 하나가 기준입니다.**', """> **2판입니다. 처음 보낸 `1102-01_4번벽_빨강문제_시뮬전달.zip` (폴더 `1102-01_wall4_final/`) 은 버리고 이 폴더만 쓰세요.** 두 판의 파일을 섞어 쓰지 마세요.
>
> 달라진 것은 하나입니다: **홀드를 벽 위로 올라온 부분만으로 다시 만들었습니다.** 이 벽은 홀드 높이를 맞추려고 3D 조각을 벽 속으로 밀어 넣어 놓은 것이라, 벽 속 부분은 실제로 없는 모양입니다. 처음 판은 벽 속에 완전히 묻힌 삼각형만 빼고 벽을 가로지르는 삼각형은 통째로 남겨서, 홀드 메시에 벽 속 부분이 섞여 있었습니다 (겉넓이 기준 홀드별 0~%d%%, 10%% 넘는 홀드 %d개).
>
> | | 처음 판 | 2판 (이 폴더) |
> |---|---|---|
> | 홀드 메시 (`parts/*.ply`, `wall_cm_full.ply`, `face_hold_label.npy`) | 벽 속 부분이 섞여 있음 | 벽 표면에서 잘라 벽 위 부분만 |
> | 홀드 크기 값 (`center_cm`, `bbox_*`, `width_cm`, `height_cm`, `protrusion_cm`, `n_tris`) | 위 메시로 계산 | 자른 메시로 다시 계산 |
> | 누르는 면 (`push_faces`, `push_area_cm2`) | 위 메시로 계산 | 자른 메시로 다시 계산 |
> | 새 필드 | | 홀드의 `cut_below_wall_ratio`, `wall.data_version` = 2 |
> | 입구, 문제, 중력, 바닥, 벽 판, 마찰, `face_label`, 파일 구조, 필드 이름 | | **같음** |

**이 문서 하나가 기준입니다.**""" % (round(100 * max(cut)), sum(c >= 0.1 for c in cut)))
    sub('| `n_tris` | number | 홀드 메시 삼각형 수 | |', '| `n_tris` | number | 홀드 메시 삼각형 수 | |\n| `cut_below_wall_ratio` | number | 받은 조각의 겉넓이 가운데 벽 속이라 잘라 낸 비율 (0~1). 참고용 | 자동 |')
    sub('| `mesh_note`, `source` | string | 메시 설명, 만든 출처 | |', '| `mesh_note`, `source` | string | 메시 설명, 만든 출처 | |\n| `data_version`, `data_version_note` | number, string | 판 번호 (2) 와 처음 판과 달라진 점 | |')
    sub('- 홀드와 벽은 **이어져 있지 않고 겹쳐 있습니다.** 벽 속에 묻힌 부분은 잘라 냈습니다.', '- 홀드와 벽은 **이어져 있지 않습니다.** 홀드 메시는 **벽 표면(`parts/wall.ply`)에서 잘라 벽 위로 올라온 부분만** 있습니다. 가장 가까운 벽 삼각형의 평면을 기준으로 잘라서, 벽 판이 꺾이는 자리 근처에서는 1~2cm 쯤 벽 속으로 남은 곳이 있을 수 있습니다.\n- 볼륨 위에 얹힌 홀드는 볼륨이 아니라 **벽**을 기준으로 잘랐습니다. 볼륨 속으로 들어간 부분은 남아 있습니다.')
    sub('| 누르는 면 (방향·넓이·기울기) | 메시에서 자동. 묶는 각 30°, 넓이 4% 미만은 버림 |', '| 누르는 면 (방향·넓이·기울기) | 벽 위로 올라온 부분의 메시에서 자동. 묶는 각 30°, 넓이 4% 미만은 버림 |')
    sub('`scripts/mesh3d/` 의 `export_wall4.py` → `apply_grips4.py` → `push_faces.py` → `apply_friction4.py` → `zip_wall4.py` (마지막이 `make_handover4.py` 를 불러 이 문서를 다시 만듦)', '`scripts/mesh3d/build_wall4_v2.py` 하나. 처음 판 폴더(`export_wall4.py` → `apply_grips4.py` → `push_faces.py` → `apply_friction4.py` 로 만든 것)를 복사한 뒤, 홀드를 벽 표면에서 자르고(`wallclip.py`) 전체 메시·크기 값·누르는 면(`push_faces.py`)·이 문서(`make_handover4.py`)를 다시 만들어 묶습니다.')
    sub('- `grip_dirs` 가 비어 있고 `no_grip` 이 true 면 당겨서는 못 쓰는 홀드입니다.', """- `grip_dirs` 가 비어 있고 `no_grip` 이 true 면 당겨서는 못 쓰는 홀드입니다.
- **모서리(면과 면이 만나는 선)에는 따로 데이터가 없습니다.** 모서리를 감아 당기는 동작(예: 홀드 오른쪽에 서서 왼쪽 면에 손을 걸고 몸 쪽으로 당김)은 홀드 입장에서 건너편 면을 누르는 것이므로, 5-2 의 누르는 면 계산으로 처리합니다. 이 경우 마찰로만 버팁니다. 턱에 걸려 마찰 없이 버티는 당기기는 입구(`grip_dirs`)가 있는 곳만 됩니다. (모서리를 자동으로 뽑아 당길 수 있는지 판정하는 방식은 시험해 보고 버렸습니다: 사람 검수와 맞지 않았음.)""")
    sub('- `is_volume` 은 크기로 자동 분류한 값이라 틀린 것이 있습니다. 빨강 홀드는 `surface` 를 쓰세요.', """- `is_volume` 은 크기로 자동 분류한 값이라 틀린 것이 있습니다. 빨강 홀드는 `surface` 를 쓰세요.
- **홀드 모양(특히 두께와 옆면)은 실측과 다를 수 있습니다.** 홀드 모양의 대부분은 받은 3D(Tripo) 조각을 사람이 눈으로 맞춰 놓은 것입니다. 사진·영상으로 복원한 실측 표면과 견주면 (2026-11-12 측정, 벽에서 가장 높은 곳, cm):

  | 홀드 | 이 폴더의 메시 | 실측 | |
  |---|---|---|---|
  | R4 (H132) | 25.8 | 16.6 | 메시가 더 두꺼움 |
  | R9 (H130) | 22.4 | 14.1 | 메시가 더 두꺼움 |
  | R1 (H050) | 12.5 | 8.5 | 메시가 더 두꺼움 |
  | R2 (H097) | 10.1 | 6.0 | 메시가 더 두꺼움 |
  | R5 (H018) | 14.7 | 12.7 | 실제는 한쪽으로 얇아지는 쐐기 모양인데 메시는 전체가 두꺼움 |
  | R6 (H041) | 25.3 | 17.9 | 홀드 밑의 벽 기준면이 실측보다 약 7cm 낮게 잡혀 있어 높이가 그만큼 크게 나옴 |
  | H051 | 5.0 | 10.3 | 메시가 더 얇음 |
  | R3 (H059) | 9.3 | 12.6 | 같은 자리 높이 차는 가운데값 0.3 으로 대체로 맞음 |
  | R7 (H070) | 8.6 | 7.6 | 맞음 |
  | R8 (H084) | 7.5 | 7.8 | 맞음 |

  영향: 큰 앞면의 방향·넓이는 덜 영향을 받고, **옆면·윗면·밑면의 넓이와 기울기, `protrusion_cm`** 이 실제와 다를 수 있습니다. 메시에 있는 수직 옆면이 실제로는 벽으로 완만하게 내려가는 면인 경우가 있습니다. notTarget 홀드는 비교하지 않았습니다.""")
    sub('작성: 지원 · 받는 사람: 주하 (시뮬레이션) · 만든 날: ', '작성: 지원 · 받는 사람: 주하 (시뮬레이션) · **2판** · 만든 날: ')
doc = doc.replace("1102-01_wall4_final/", TOPN + "/") if TOPN != "1102-01_wall4_final" else doc
open(D + "HANDOVER.md", "w", encoding="utf-8").write(doc)
print("HANDOVER.md %d자, face_label %d개 (예: L50 → %d, H018 → %d)" % (len(doc), len(fl), fl.get("L50", -1), fl["H018"]))
