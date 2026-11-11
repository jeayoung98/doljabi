# 벽·홀드 3D 데이터 명세 (시뮬레이션 전달용)

작성: 지원 · 대상: 주하 (시뮬레이션) · 버전 v0.1 (2026-11-10)

벽 하나 = 폴더 하나(`final/`)입니다. API 응답처럼, 각 JSON 파일을 "응답 하나"로 보고 필드·타입·단위를 정리했습니다.

| 벽 | 폴더 | 상태 |
|---|---|---|
| 1102암장 01 검정·빨강 벽 (`wall_id: 1102-01`) | `out/mesh3d/bkred_1102/final/` | v0.1 명세 형식 그대로 |
| 1102암장 02.b 민트·주황 벽 (`wall_id: 1102-02b`) | `out/mesh3d/b_mintorange_1102/final/` | 고해상도로 다시 만드는 중. 끝나면 이 형식으로 맞춤 |

---

## 1. 폴더 구조

```
final/
├─ wall_cm_full.ply              벽 + 홀드 전체 메시 (한 덩어리)
├─ face_hold_label.npy           wall_cm_full.ply 의 면마다 홀드 번호 (0 = 벽)
├─ frame.json                    원본 복원 좌표 → 벽 좌표 변환 (참고용)
├─ check_roles.png               확인 그림 (빨강 = target, 그 외 색 = notTarget, 회색 = 벽)
├─ parts/
│  ├─ wall.ply                   홀드를 뺀 벽 면만
│  └─ H001.ply … H###.ply        홀드 하나당 메시 하나
└─ sim_export/
   ├─ problems/
   │  ├─ 1102-01-P1.json         ★ 문제 하나 = 파일 하나. 벽의 모든 홀드 + 이 문제 기준 role(target/notTarget)
   │  └─ 1102-01-P2.json
   ├─ problems.json              문제 목록 요약
   ├─ holds_wall_cm.json         벽 정보 + 홀드 목록 (문제와 상관없는 공통 정보)
   └─ cameras_wall_cm.json       사진 카메라 (사진 픽셀 ↔ 벽 3D, 필요할 때만)
```

**시뮬은 `sim_export/problems/<problem_id>.json` 하나만 읽으면 됩니다.** 벽 정보, 문제 정보, 모든 홀드(이 문제 기준 role 포함)가 다 들어 있습니다.

같은 벽에서도 문제마다 target 이 다릅니다. 01 벽은 문제가 두 개입니다.

| problem_id | 문제 | target | notTarget |
|---|---|---|---|
| `1102-01-P1` | 검정 홀드 문제 | 검정 문제 홀드 | 나머지 전부 (빨강 문제 홀드 포함) |
| `1102-01-P2` | 빨강 홀드 문제 | 빨강 문제 홀드 | 나머지 전부 (검정 문제 홀드 포함) |

---

## 2. 공통 규칙

| 항목 | 값 |
|---|---|
| 길이 단위 | **cm** (시뮬에서 m 로 쓰려면 `/100`) |
| 좌표계 | 오른손. **x** = 벽 정면에서 본 오른쪽, **y** = 위, **z** = 벽 밖(클라이머 쪽). 벽 안쪽은 `-z` |
| 중력 | 벽마다 다름 → **반드시 `wall.gravity_unit_in_wall_frame` 을 읽어서 사용**. 중력 가속도 = `9.81 * gravity_unit_in_wall_frame` (m/s²) |
| 원점 | 벽마다 다름 (`wall.frame` 설명 참고). 01 벽은 벽 가운데, 02.b 벽은 y=0 이 바닥 |
| ID | 문자열. 홀드 `H001`처럼 벽 안에서만 유일 → 벽 밖에서 쓸 땐 `wall_id + hold_id` |
| 색 이름 | `red, orange, yellow, green, mint, blue, purple, pink, black, white, gray` 중 하나 |
| 메시 파일 | PLY (binary little endian). **trimesh 로 읽을 땐 `process=False`** (면 순서 유지). 꼭짓점: `x y z`(double, cm), `nx ny nz`(double), `red green blue`(uchar). 면: 삼각형 |

> 01 벽은 y 가 **중력 반대가 아니라 주 벽판 방향**입니다 (벽이 약 23° 오버행). 그래서 중력 벡터가 `[0, -0.92, 0.39]` 입니다. 02.b 벽은 `[0, -1, 0]`.

---

## 3. `sim_export/problems/<problem_id>.json` (메인, 문제별)

```ts
type ProblemHoldsResponse = {
  problem: Problem;                // 4장
  wall: Wall;                      // 아래 Wall
  holds: ProblemHold[];            // 벽의 모든 홀드 (target + notTarget)
};

type ProblemHold = Hold & {        // 아래 Hold 의 모든 필드 + role
  role: "target" | "notTarget";    // 이 문제 기준. target = 이 문제에서 잡아도 되는 홀드
};
```

```json
{
  "problem": { "problem_id": "1102-01-P2", "name": "빨강 홀드 문제", "wall_id": "1102-01", "colors": ["red"],
               "target_hold_ids": ["H020", "H043", "…"], "start_hold_ids": [], "top_hold_ids": [], "…": "…" },
  "wall": { "wall_id": "1102-01", "gravity_unit_in_wall_frame": [0.0, -0.92, 0.39], "…": "…" },
  "holds": [
    { "hold_id": "H020", "role": "target",    "problem_ids": ["1102-01-P2"], "source_id": "R5", "color": "red",   "…": "…" },
    { "hold_id": "H033", "role": "notTarget", "problem_ids": ["1102-01-P1"], "source_id": "K6", "color": "black", "…": "…" },
    { "hold_id": "H001", "role": "notTarget", "problem_ids": [],             "source_id": null, "color": "orange", "…": "…" }
  ]
}
```

- notTarget 홀드도 **지우지 않고 다 넣습니다.** 실제 벽처럼 몸·발이 닿을 수 있는 물체이고, 규칙상 잡으면 안 되는 홀드입니다.
- 다른 문제의 홀드(위 예시 H033)도 이 문제에서는 notTarget 입니다.

---

## 3-1. `sim_export/holds_wall_cm.json` (벽 공통)

문제와 상관없는 벽·홀드 정보입니다. 문제별 파일에도 같은 내용이 들어 있어서, 보통은 따로 읽을 필요가 없습니다.

### 타입

```ts
type HoldsWallResponse = {
  wall: Wall;
  holds: Hold[];
};

type Wall = {
  wall_id: string;                               // "1102-01"
  gym: string;                                   // "1102암장"
  name: string;                                  // "검정·빨강 홀드 벽"
  units: "cm";
  frame: string;                                 // 좌표계 설명 (사람이 읽는 용)
  gravity_unit_in_wall_frame: [number, number, number];  // 단위 벡터
  floor_y_cm: number | null;                     // 바닥 높이(y). 모르면 null
  mesh_full: string;                             // "wall_cm_full.ply"  (final/ 기준 상대 경로)
  mesh_wall: string;                             // "parts/wall.ply"
  face_hold_label: string;                       // "face_hold_label.npy"
  n_holds: number;
  problem_ids: string[];                         // 이 벽의 문제들 ["1102-01-P1", "1102-01-P2"]
  mesh_note: string;                             // 메시 해상도 설명
  n_tris_wall: number;                           // 벽 삼각형 수
  n_tris_holds: number;                          // 홀드 삼각형 수 합
};

type Hold = {
  hold_id: string;                               // "H001" … 위→아래, 왼→오 순서로 번호
  problem_ids: string[];                         // 이 홀드를 target 으로 쓰는 문제들. 어느 문제에도 없으면 []
  source_id: string | null;                      // 사람이 확정할 때 쓴 이름 (K1, R3, V-O2 …). 자동 검출은 null
  color: string;                                 // 색 이름 (2장 표)
  is_volume: boolean;                            // 볼륨(큰 덩어리)이면 true
  file: string;                                  // "parts/H001.ply"
  center_cm: [number, number, number];           // 홀드 표면 꼭짓점 평균
  bbox_min_cm: [number, number, number];         // 축 정렬 박스 (벽 좌표)
  bbox_max_cm: [number, number, number];
  width_cm: number;                              // 벽면을 따라 잰 가로
  height_cm: number;                             // 벽면을 따라 잰 세로
  protrusion_cm: number;                         // 주변 벽면에서 가장 많이 나온 높이
  wall_normal: [number, number, number];         // 홀드 주변 벽면의 법선 (단위 벡터, 벽 밖 방향)
  n_tris: number;                                // 메시 삼각형 수
  mesh_detail: "outline_heightfield" | "lowres";  // 외곽선 모양대로 만든 매끈한 닫힌 입체 / 예전 저해상도 면 (외곽선을 못 만든 것)
  hold_type: "jug" | "crimp" | "sloper" | "pinch" | "pocket" | "volume" | "chip" | "unknown" | "nothold" | null;  // 사람이 붙인 홀드 종류 (아직 안 붙였으면 null)
  wall_point_cm: [number, number, number];      // 홀드 주변 벽면 위의 한 점 (wall_normal 과 함께 벽면 평면)
  outline_cm: number[][][] | null;               // 사람이 그린 정면 외곽선 (x, y cm, 조각 여러 개). 없으면 null
  outline_source: "user" | "auto" | null;        // 홀드 모양을 만든 외곽선: 사람이 그린 것 / 자동으로 딴 윤곽
  outline_cm_auto?: number[][][];                // outline_source 가 "auto" 일 때 쓴 윤곽
};
```

### 예시 (01 벽, 일부)

```json
{
  "wall": {
    "wall_id": "1102-01", "gym": "1102암장", "name": "검정·빨강 홀드 벽", "units": "cm",
    "frame": "x 벽 정면에서 본 오른쪽, y 주 벽판을 따라 위(중력 아님), z 벽 밖(클라이머 쪽). 원점 x·y 벽 가운데, z=0 주 벽판",
    "gravity_unit_in_wall_frame": [0.0, -0.92, 0.39], "floor_y_cm": null,
    "mesh_full": "wall_cm_full.ply", "mesh_wall": "parts/wall.ply", "face_hold_label": "face_hold_label.npy",
    "n_holds": 151, "problem_ids": ["1102-01-P1", "1102-01-P2"]
  },
  "holds": [
    {
      "hold_id": "H020", "problem_ids": ["1102-01-P2"], "source_id": "R5",
      "color": "red", "is_volume": false, "file": "parts/H020.ply",
      "center_cm": [-92.27, 147.05, -1.66], "bbox_min_cm": [-108.71, 129.0, -11.39], "bbox_max_cm": [-73.14, 165.5, 6.24],
      "width_cm": 35.3, "height_cm": 37.9, "protrusion_cm": 10.3, "wall_normal": [-0.441, -0.202, 0.875], "n_tris": 3256
    }
  ]
}
```
(실제 파일 값. 빨강 문제 홀드 R5)

### role 규칙
- role 은 **문제마다 다르기 때문에** 벽 공통 파일에는 없고, 문제별 파일(3장)에만 있습니다.
- 문제 P 기준: `P.problem_id ∈ hold.problem_ids` 이면 target, 아니면 notTarget. 문제별 파일의 `role` 이 이 규칙으로 계산된 값입니다.

---

## 4. `sim_export/problems.json`

```ts
type ProblemsResponse = { problems: Problem[] };

type Problem = {
  problem_id: string;          // "1102-01-P1"  (= wall_id + "-P" + 번호)
  name: string;                // "검정 홀드 문제"
  gym: string;
  wall_id: string;             // holds_wall_cm.json 의 wall.wall_id 와 같음
  colors: string[];            // 문제 홀드 색 ["black"]. 같은 색 문제가 여럿일 수 있음 (문제는 색이 아니라 target_hold_ids 로 구분)
  display_color: string | null; // 화면 표시용 색 "#rrggbb" (3D 문제 편집에서 정함, 시뮬에는 안 써도 됨)
  grade: string | null;        // 난이도 (아직 없음)
  target_hold_ids: string[];   // 이 문제의 홀드 (hold_id 목록)
  start_hold_ids: string[];    // 시작 홀드 (아직 비어 있음, 정해지면 채움)
  top_hold_ids: string[];      // 탑(완등) 홀드 (아직 비어 있음)
  note: string;
};
```

```json
{ "problems": [ {
  "problem_id": "1102-01-P1", "name": "검정 홀드 문제", "gym": "1102암장", "wall_id": "1102-01",
  "colors": ["black"], "grade": null,
  "target_hold_ids": ["H033", "H036", "…"], "start_hold_ids": [], "top_hold_ids": [],
  "note": "문제 홀드 = 사람이 확정한 검정 홀드. 시작·탑 홀드는 아직 지정 안 됨"
}, {
  "problem_id": "1102-01-P2", "name": "빨강 홀드 문제", "colors": ["red"], "target_hold_ids": ["H020", "H043", "…"], "…": "…"
} ] }
```


### 01 벽 문제 홀드 번호 (현재)

| 문제 | target hold_id (확정 이름) |
|---|---|
| `1102-01-P1` 검정 홀드 문제 | H033 (K6), H036 (K4), H054 (K2), H066 (K3), H091 (K1), H103 (K9), H116 (K11), H122 (K7), H135 (K5) |
| `1102-01-P2` 빨강 홀드 문제 | H020 (R5), H043 (R6), H051 (R1), H060 (R3), H073 (R7), H092 (R8), H109 (R2), H137 (R9), H139 (R4) |

홀드 전체 151개 = 검정 문제 9 + 빨강 문제 9 + 그 외 133.

---

## 5. 메시 파일

| 파일 | 내용 | 쓰는 곳 |
|---|---|---|
| `wall_cm_full.ply` | 벽 + 모든 홀드 한 덩어리 | 렌더링, 광선 교차 |
| `face_hold_label.npy` | `int16[면 수]`. `wall_cm_full.ply` 의 i 번째 면이 홀드 `H{k:03d}` 면 `k`, 벽이면 `0` | 접촉한 면 → 어느 홀드인지 |
| `parts/wall.ply` | 벽 면만 | 충돌체(벽) |
| `parts/H###.ply` | 홀드 하나 | 충돌체(홀드), 홀드별 계수 붙이기 |

주의할 점:
- 홀드 메시는 **사진에 보인 바깥 면만** 있습니다. 벽에 붙은 안쪽 면은 없어서 닫힌 부피가 아닙니다.
- MuJoCo 처럼 메시 충돌을 **볼록 껍질(convex hull)** 로 처리하는 엔진에서는:
  - 홀드: 대부분 그대로 써도 됩니다.
  - 벽: 판이 꺾여 오목하므로 `wall.ply` 를 판별로 나누거나, CoACD/V-HACD 로 볼록 분해해야 합니다.
- 메시 크기 (01 벽): **벽 8만 삼각형(가볍게 줄임) + 홀드 약 234만 삼각형(최대한 자세하게)**, `wall_cm_full.ply` 약 92MB.
  - 홀드는 **정면 외곽선 안을 0.3cm 격자로 채운 높이면 + 바닥면**입니다. 가장자리 = 외곽선, 바닥 = 그 자리 벽면이라 벽에 딱 붙습니다.
    높이는 원본 점구름(점 간격 약 0.3cm)에서 가져와 매끈하게 다듬었습니다. 정면 높이면이라 홀드 아래로 파인 부분(언더컷)은 없습니다.
  - 벽도 원본 점구름으로 만든 매끈한 면이고, 홀드 자리는 주변 벽면으로 메웠습니다 (홀드를 떼어 낸 벽).
  - 홀드와 벽은 **서로 이어지지 않은 별도 메시**입니다 (홀드가 벽 위에 얹혀 있는 형태)
  - 충돌 계산이 무거우면 홀드를 줄여 쓰세요 (예: Open3D `simplify_quadric_decimation`). 원본 해상도는 그대로 남겨 둡니다

---

## 6. `sim_export/cameras_wall_cm.json` (선택)

사진 픽셀을 벽 3D 로 옮길 때만 필요합니다 (예: 사진 속 사람 관절 → 벽 위 위치).

```ts
type CamerasResponse = {
  units: "cm";
  convention: string;                        // "x_cam = R @ X_wall + t_cm"
  image_root: string;                        // 이미지 경로 앞부분
  cameras: { [camera_id: string]: {
    model: "OPENCV"; width: number; height: number;
    params: [fx, fy, cx, cy, k1, k2, p1, p2];  // number[8]
  } };
  images: {
    name: string;                            // 이미지 파일 (image_root 기준)
    camera: string;                          // cameras 의 키
    R: number[][];                           // 3x3, 벽 → 카메라 회전
    t_cm: [number, number, number];
    center_cm: [number, number, number];     // 카메라 위치 (벽 좌표)
  }[];
};
```

픽셀 (u, v) → 벽 위 점:
1. OPENCV 왜곡 보정
2. `d_cam = K⁻¹ [u, v, 1]`
3. `o = -Rᵀ t`, `d = Rᵀ d_cam`
4. 광선을 `wall_cm_full.ply` 와 교차 (예: trimesh `ray.intersects_location`)

---

## 7. 읽는 예시 (Python)

```python
import json, numpy as np, trimesh
from scipy.spatial import cKDTree
D = "out/mesh3d/bkred_1102/final/"
J = json.load(open(D + "sim_export/problems/1102-01-P2.json", encoding="utf-8"))   # 빨강 문제

g = 9.81 * np.array(J["wall"]["gravity_unit_in_wall_frame"])            # m/s², 벽 좌표
targets = [h for h in J["holds"] if h["role"] == "target"]               # 이 문제에서 잡을 홀드
others  = [h for h in J["holds"] if h["role"] == "notTarget"]            # 잡으면 안 되는 홀드 (충돌체로는 있음)
wall = trimesh.load(D + J["wall"]["mesh_wall"], process=False); wall.apply_scale(0.01)        # cm → m
hold_meshes = {h["hold_id"]: trimesh.load(D + h["file"], process=False).apply_scale(0.01) for h in J["holds"]}

# 접촉점이 어느 홀드인지: 전체 메시의 가장 가까운 면 → 라벨
#   ※ process=False 필수. 기본값(True)은 꼭짓점을 합치면서 면 순서가 바뀌어 라벨과 어긋남
full = trimesh.load(D + J["wall"]["mesh_full"], process=False); lab = np.load(D + J["wall"]["face_hold_label"])
tree = cKDTree(full.triangles_center)
_, f = tree.query([-91.0, 144.0, 5.0])                                   # cm
print("벽" if lab[f] == 0 else f"H{lab[f]:03d}")
```

---

## 8. 다음에 추가될 필드 (목요일 오전 목표)

아래 필드는 아직 없습니다. 이름과 자리를 미리 정해 두었으니, 시뮬 코드에서는 **없으면 기본값**으로 처리해 주세요.

| 위치 | 필드 | 타입 | 내용 |
|---|---|---|---|
| `Hold` | `friction` | `number \| null` | 기본 마찰 계수 |
| `Hold` | `grip_dirs` | `{ dir: [x,y,z], coef: number }[] \| null` | 힘 방향별 계수. 이 방향으로 당길 때 잘 버팀 (외곽선 힘 방향 라벨에서 계산) |
| `Problem` | `start_hold_ids`, `top_hold_ids` | `string[]` | 채워질 예정 |
| `Wall` | `floor_y_cm` | `number` | 01 벽도 바닥 높이 채울 예정 |

## 9. 알려진 한계

- 01 벽: 확정 홀드 19개(검정 9, 빨강 10) 중 **빨강 R12 는 바로 옆 R9 와 한 홀드로 합쳐졌습니다.** 아주 가까운 작은 홀드라 따로 떼어 내지 못했어요. 그래서 target 은 검정 문제 9개, 빨강 문제 9개입니다.
- notTarget 홀드는 색·돌출로 자동 검출한 것이라, 작은 칩·나사 구멍 덩어리가 섞이거나 붙어 있는 홀드 둘이 하나로 잡혔을 수 있습니다.
- 홀드와 벽 사이에 아주 작은 틈(1cm 안팎)이 있을 수 있습니다. 홀드는 원본 점, 벽은 평평하게 정리한 메시라서입니다.
- 정확도: 홀드 위치 오차 약 2cm. 01 벽의 중력 방향 오차 ±2°.
