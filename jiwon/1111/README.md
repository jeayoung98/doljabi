# 11/11 3D 문제 편집기 · 중력 바로잡기 · 문제 5개 · Tripo 합성 · c·d·e 벽

- 지라: S15P31A203-462 (정리) · 노션: 11/11 페이지 없음
- 대상: 1102 암장 01 벽(검정·빨강). 시뮬레이션 담당(주하)에게 넘길 벽·홀드·문제 데이터를 만드는 날

## 1. 3D 위에서 문제·홀드 고치기

- 3D 메시는 예전 부조(relief) 메시를 그대로 쓰기로 결정. 고친 기록은 `relief_edits.py` 로 다시 적용
- 3D 화면(`../1112/tools/problem_viewer3d.html`, 서버 `../1112/scripts/mesh3d/outline_server.py` 의 `/3d`)에서 문제 나누기, 새 홀드 그리기, 홀드↔벽 바꾸기, 합치기
- `export_viewer3d.py`(화면 데이터) → `apply_problems.py`(문제 소속만 빠르게) → `apply_relief.py`(시뮬 파일 재생성), `replay_ops3d.py`(화면과 같은 계산으로 다시 적용)
- 홀드 모양 정리: `outline_holds_mesh.py`(사람이 그린 정면 외곽선 그대로), `volume_lowpoly.py`(볼륨을 각진 판 몇 장으로), `model_hold.py`, `relief_patch_from_cloud.py`

확인 그림 (`results/bkred/check_*.png`): 빨강 문제 홀드 R1~R9·H051 의 [사진 | 3D] 모습(`*_look`), 가로·세로 단면(`*_secs`), 높이 지도(`R4_heightmap`), 배치(`R9_layout`).

## 2. 중력 방향을 13° 바로잡기

- 이전 값 `[0, -0.92, 0.39]`(23° 오버행)은 LiDAR 로 잰 **왼쪽 큰 판** 각도를 주 벽판에 잘못 붙인 것
- 3D 에 찍힌 **바닥 매트 면**(7,500점, rms 0.8cm)의 법선으로 다시 구함 → `[-0.069, -0.982, 0.178]`, 바닥 평면 `floor_plane` 추가
- LiDAR 벽판 각도(10.8°, 23.0°)와 1° 안으로 일치. 스크립트는 `../1112/scripts/mesh3d/set_floor_bkred.py`
- 결과: 빨강 문제 시작 홀드 130cm, 탑 339cm, 벽 맨 위 444cm

## 3. 문제 5개로 나누기

왼쪽 벽판 = 보라 / 검정 A / 빨강, 오른쪽 벽판 = 검정 B / 파랑. 문제마다 홀드를 target / notTarget 으로 (`bkred_problems.py`, `build_bkred_final.py`).
보라 홀드는 벽 왼쪽 끝이 3D 로 뭉개져 1개만 잡힘 → 다음 날 Tripo 3D 로 보완하는 쪽으로.

## 4. 받은 3D(Tripo) 모양을 우리 자리·크기에 합성

- 사용자 방침: **위치·크기·돌출은 우리 3D, 홀드 모양·분리는 받은 GLB**
- 짝 맞추기 도구 `tools/match_tool.html`(틀린그림 찾기처럼 두 정면을 나란히, `make_match_tool.py`) → 묶음 42개
- `tripo_composite.py`: 홀드 52개 교체 → `results/tripo/report.json`, 비교 그림 `results/tripo/H070.png`

## 5. c·d·e 벽 복원 (서버)

PC 로 내려받지 않고 서버가 드라이브에서 직접 받아 COLMAP (`prep_cde.py`, `run_cde_server.sh`, `run_cde_dense_half.sh`, `auto_dense_cde*.sh`, `resume_dense_cde.sh`).
입력 c 354장, d 359장, e 158장. e 벽 dense 점 1,020만 개. 촬영 각도 진단 `cam_angle.py`, 가벼운 보기 메시 `view_mesh_cde.py`.
02.b 벽 빈 곳 진단·복구: `diag_b_capture.py`, `diag_b_holes.py`, `diag_b_fill.py`, `recover_b_wall.py`.

## 6. 3D 벽에서 힘 방향 단계 계수 화면

`scripts/force_dir/outline_layers_wall.py` 가 3D 벽의 문제 홀드로 [외곽선 힘 방향](../1028) 지정 화면을 만듦 → `tools/1102-01-P2_빨강_외곽선힘방향_단계계수.html` (빨강 문제, 1차 판단 `cfg_bkred_red_layers.py`).
같은 날 "입구(손가락이 걸리는 턱)와 깊이만 사람이 긋고 나머지는 계산" 방식으로 바꾸기로 해 11/13 의 입구 긋기 화면으로 이어짐.
