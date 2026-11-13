# 11/13 4번 벽 3판(문제 4개) 전달 · 입구·누르는 면 · 근육 모델 관절 한계 v2

- 지라: S15P31A203-462 (정리) · 노션: 11/13 페이지 없음

## 1. 4번 벽 3판 — 시뮬 입력 데이터 완성본

인수인계 문서: [`docs/HANDOVER_wall4_v3.md`](docs/HANDOVER_wall4_v3.md) (사람과 AI 가 이 문서 하나로 데이터를 쓸 수 있게 작성)

| | 2판 (11/12) | 3판 (11/13) |
| --- | --- | --- |
| 문제 | 빨강 하나 | **4개**: 검정 A 13 · 빨강 11 · 검정 B 12 · 파랑 12 |
| 홀드 | 84개 | **114개** (새로 만든 모양 40, 받은 3D 68, 우리 3D 6) |
| 홀드 메시 | 벽 위 부분만 | **겉으로 보이는 면만** (볼륨·다른 홀드에 묻힌 부분도 뺌) |
| 입구 (당기는 힘) | 16개 / 홀드 8개 | **68개 / 홀드 40개**, 턱 없음 3개 |
| 누르는 면 | 빨강 10개 | **홀드 114개 전부, 면 514개** |

문제 사진 (`results/problem_photos/`): 실제 벽 사진 위에 문제마다 홀드 윤곽과 이름 (`problem_photos_v3.py`).

### 만드는 순서

```
export_wall4_v3.py → check_occlusion_v3.py → grips4_export.py → (사람이 tools/grips4.html 에서 입구 긋기)
→ apply_grips4.py → push_faces.py → apply_friction4.py → make_handover4_v3.py (문서 + zip)
```

- `push_faces.py`: 누르는 면 자동 추출 — 홀드 겉면을 보는 방향이 비슷한 면끼리 묶음
- `apply_friction4.py`: 마찰 계수 표와 계산 방식 (값은 임시, 근거는 인수인계 7장)
- `move_grips_with_hold.py`: 홀드를 옮기거나 키운 뒤 그어 둔 입구도 같이 옮김
- `model_from_cloud.py`: 점 구름에서 겉모양 + 사진에서 보이는 손 넣는 구멍 (11/12 피드백 반영: 크기·높이는 점 구름, 생김새는 사진)
- 안전장치: 이미 전달한 1·2판을 덮어쓰는 스크립트(`export_wall4.py`, `build_wall4_v2.py`, `zip_wall4.py`)는 환경변수 없이는 안 돎

확인 그림·수치 (`results/bkred/`, `results/tripo/`)

- `check_roles.png`: 문제 홀드 분류, `check_mesh_vs_real_sections_v3.png` + `mesh_vs_real_v3.csv`: 3판 홀드와 실측 단면 비교
- `vs_ours.png` / `vs_ours.json`: 4번 벽 홀드가 우리 3D 의 같은 홀드와 자리·크기가 얼마나 같은지
- `focus_list.json`: 사람이 확인할 홀드 목록, `grips4/data.json`: 입구 긋기 화면 자료
- 3D 세션이 넘긴 인수인계: `docs/인수인계_계수지정_1113.md`

도구: `tools/grips4.html`(입구·깊이 긋기), `tools/compare3d.html`(홀드별 후보 모양 4분할 비교·선택).

## 2. 근육 모델로 관절 최대 토크 v2 (시뮬 2번용)

시뮬 담당에게서 넘겨받은 일: MyoFullBody 근육 모델에서 뽑은 관절 최대 토크가 다리에서 2~4배 크게 나오는 문제.
결과 `results/physim/joint_limits_v2.json`(2번 시뮬이 읽는 형식), 요약 `joint_limits_v2.md`, 방법 `README_v2.md`.

- 원본 재현 16개 관절 일치 → 원인 쪼개기: 근육 최대 힘이 큼 + 길이-힘 곡선이 납작함 + 같은 쪽 근육을 전부 활성도 1 로 합산
- 방향 부호 5개 중 shoulder_rot 이 원본부터 뒤집혀 있어 바로잡음
- 문헌값(젊은 남성)을 61kg·172cm 에 맞춰 최대 토크로, 곡선 모양은 근육 모델 것을 배율만 맞춤 → 문헌 32개 방향 중 30개 반영
- 계산 스크립트는 서버(`~/myosim/sim1/limits/`)에 있음. 2번 시뮬과의 비교는 2번 코드가 없어 아직 못 함
