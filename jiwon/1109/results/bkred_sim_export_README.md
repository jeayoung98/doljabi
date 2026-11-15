# 11/02 검정·빨강 벽: 채점 시뮬용 좌표 정리

## 좌표계 (모든 벽 파일 공통)
- 단위: **cm** (m 아님, 시뮬에서 /100)
- x = 벽 정면에서 본 오른쪽, y = 위 (주 벽판을 따라), z = 벽 밖 (클라이머 쪽). **벽 안쪽은 −z**. 오른손 좌표계
- 원점: x·y = 벽 메시 꼭짓점 평균 (대략 벽 가운데), z = 0 = 주 벽판 평면
- **y는 중력 방향이 아님.** 주 벽판이 약 **23° 오버행**이다 (폴리캠 LiDAR로 잼, 오차 ±2° 정도)
  - 벽 좌표에서 중력 방향(단위 벡터) ≈ **(0, −0.92, +0.39)** → g = 9.81 × 이 벡터
  - 다른 판 기울기: `../blender/wall_cm_panels_300k_panels.json` (`tilt_from_vertical_deg`는 주 판 기준 상대값)
- 변환 정의: `../blender/wall_cm_panels_300k_frame.json`

## 파일
| 파일 | 내용 |
|---|---|
| `../blender/wall_cm_panels_300k.ply` | 벽 전체 (판 평평하게 정리, 홀드 포함) |
| `../blender/wall_cm_panels_300k_parts/wall.ply`, `hold_001~076.ply` | 벽과 홀드를 **따로 나눈 PLY** (MJCF geom/body 아님). 번호는 위→아래, 왼→오 |
| `holds_wall_cm.json` | 홀드별 중심·bbox(cm)·평균색. 돌출 1.5cm 이상 자동 분리라 **모든 색 홀드 + 일부 잡음 조각** 포함, 문제 홀드 표시 없음 |
| `cameras_wall_cm.json` | 사진 40장 카메라. 벽 cm 좌표 기준 `x_cam = R @ X_wall + t`, OPENCV 왜곡(k1,k2,p1,p2) |
| `../images/img_XX.jpg`, `img2_XX.jpg` | 기준 사진 (3024×4032) |
| `check_projection.jpg` | 검증: 홀드 중심을 사진에 투영한 것 (홀드 위에 겹침) |

## 픽셀 → 벽 3D
사진 한 장의 픽셀 (u, v) → 왜곡 보정 → 광선 `d_cam = K⁻¹[u,v,1]` → 벽 좌표 광선 `o = −Rᵀt`, `d = Rᵀ d_cam` → 벽 메시와 교차 (예: trimesh `ray.intersects_location`).
