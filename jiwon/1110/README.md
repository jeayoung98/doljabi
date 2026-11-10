# 11/10 검정·빨강 벽 홀드 고해상도화 + 02.b 벽 모델 잇기

- 지라: S15P31A203-462 (정리) · 노션: 11/10 페이지 없음 (11.09 페이지의 "홀드 메시 재생성"이 이날 작업으로 이어짐)

## 1. 1102 검정·빨강 벽: 홀드를 원본 점 구름으로 다시 만들기

사용자 피드백 "홀드가 3D 를 너무 못 잡아낸다"에서 시작했습니다. 원본 점은 홀드당 5~30만 개로 충분했는데,
메시를 만들 때 점 간격 0.5cm·법선 범위 2cm 로 굴곡을 뭉갠 것이 원인이었습니다.

| 스크립트 | 하는 일 |
| --- | --- |
| `scripts/mesh3d/refine_holds_hires.py` | 홀드 면 근처 원본 점 → 0.2cm 격자 → 가까운 카메라 쪽 법선 → Poisson → 실제 점에서 먼 면 삭제. 벽은 줄여서 가볍게 |
| `scripts/mesh3d/render_front.py` | 벽 정면 정사영 (사진색 / 홀드 분류색) → 외곽선 도구 배경 |
| `scripts/mesh3d/render_hold_check.py` | 홀드마다 [이전 \| 지금] 비교 렌더 |
| `scripts/mesh3d/check_bkred_roles.py` | 사진색 vs 문제 홀드(target)·다른 홀드·벽 분류 확인 그림 |

그림 (`results/bkred/`): `check_hires.png` (고해상도 홀드), `check_roles.png` (문제 홀드 분류), `front_seg.png` (정면 분류), `dbg_bkred_panels.png` (벽판 나누기).
`DATA_SPEC_1110.md` 는 이날 기준 시뮬 전달 명세 (뒤에 11/11·11/12 판으로 갱신).

## 2. 02.b 벽: 따로 복원된 모델 잇기

COLMAP 이 근접 영상과 벽 전체를 서로 다른 모델로 나눠 복원했습니다.

| 스크립트 | 방법 |
| --- | --- |
| `link_models_b.py` | 같은 DB 의 검증된 매칭에서 3D-3D 대응 → 배율 포함 Umeyama + RANSAC |
| `link_models_sift_b.py` | 위 방법이 거리 차이로 실패 → 근접 프레임을 여러 배율로 줄여 벽 사진과 SIFT 매칭 → 기본행렬 RANSAC → 3D-3D 대응 |
| `align_all_b.py` | 전체 합친 모델 → LiDAR 변환 (공통 4K 프레임 카메라 중심 기준) |
| `prep_b_all.py`, `run_b_all_server.sh`, `run_colmap.sh` | 원본 전부(기기별 = 카메라 하나)를 서버 COLMAP 입력으로 |
| `build_b_wall.py` | **최종 빌드**: 영상 3D 3개 + LiDAR → 벽 좌표(cm, y = 중력 위) 메시·홀드·카메라 |

결과: `results/b_mintorange/` (`holds_wall_cm.json` 홀드 11개, `sim_export_README.md`, `lidar_fit_all.json`).
