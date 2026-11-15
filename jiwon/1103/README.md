# 11/03 벽 3D 프로세스화·동작 라벨링 도구

## 벽 3D 모델링 프로세스화 (폴리캠 + 사진·영상 + Blender)

- 지라: S15P31A203-314
- 폴리캠 스캔 스케일 맞추기, COLMAP, 포인트클라우드 병합, 홀드 편집기, Blender 정리
- 노션: [벽 3D 모델링 프로세스화 (폴리캠 + 사진·영상 + Blender)](https://app.notion.com/p/40e239a7dca7819aa1aae80c5d7bb99c)

| 파일 |
| --- |
| `scripts/mesh3d/README_홀드3D_프로세스.md` |
| `scripts/mesh3d/prep_images.py` |
| `scripts/mesh3d/run_colmap.sh` |
| `scripts/mesh3d/polycam_scale.py` |
| `scripts/mesh3d/scale_between.py` |
| `scripts/mesh3d/merge_clouds.py` |
| `scripts/mesh3d/export_wall_cm.py` |
| `scripts/mesh3d/read_edited_ply.py` |
| `scripts/mesh3d/hold_lift_io.py` |
| `scripts/mesh3d/make_hold_editor.py` |
| `scripts/mesh3d/hold_editor.html` |
| `scripts/mesh3d/make_relief_viewer.py` |
| `scripts/mesh3d/relief_viewer.html` |
| `scripts/mesh3d/make_wall_gif.py` |
| `scripts/mesh3d/make_poisson_gif.py` |
| `scripts/mesh3d/blender_setup.py` |
| `scripts/mesh3d/blender_setup_parts.py` |

## 등반 영상 동작 분할·대표 동작 라벨링 도구

- 지라: S15P31A203-310
- 키프레임 라벨러 HTML, 구글 시트 연동(Apps Script), 로컬 서버·감시 스크립트, 실행 배치 파일
- 노션: [다음 자세 추천 진행 방향 (흐름도)](https://app.notion.com/p/40e239a7dca7812492e4ed4760f73f8c)

| 파일 |
| --- |
| `tools/doljabi_kf_labeler.html` |
| `scripts/kf_sheet_Code.gs` |
| `scripts/seq_labeler_server.py` |
| `scripts/seq_watch.py` |
| `tools/검수툴 열기.bat` |
| `tools/대표동작 검수툴 열기(v2).bat` |
| `tools/자동추출.bat` |

## 결과: 검정·빨강 벽 메시 (벽 단순화 + 홀드별 PLY)

`results/wall_mesh/` — 1102암장 01 검정·빨강 벽. 벽은 판 단위로 평평하게 정리(30만 삼각형 메시에서 분리), 홀드는 돌출 1.5cm 이상 자동 분리한 조각 하나당 PLY 하나.

| 파일 | 내용 |
| --- | --- |
| `parts/wall.ply` | 홀드를 뺀 벽 |
| `parts/hold_001.ply` ~ `hold_076.ply` | 홀드별 메시 (번호는 위→아래, 왼→오) |
| `holds_wall_cm.json` | 홀드별 중심·bbox(cm)·평균색, `file` 은 `parts/` 기준 |
| `cameras_wall_cm.json` | 사진 40장 카메라 (`x_cam = R @ X_wall + t`, cm) |
| `frame.json` | 복원 좌표 → 벽 좌표(cm) 변환 |
| `panels.json` | 벽판 평면들 (법선·기울기) |

- 좌표: cm, x = 벽 정면에서 본 오른쪽, y = 주 벽판을 따라 위(중력 아님, 약 23° 오버행), z = 벽 밖
- 중력 방향(벽 좌표) ≈ (0, -0.92, 0.39)
- 자동 분리라 문제 홀드 표시가 없고 일부 잡음 조각·벽판 덩어리가 섞여 있음

## 그림·화면 모음 (포트폴리오용)

| 파일 | 내용 |
| --- | --- |
| `figures/bkred_wall_rotate_merged_filled.gif` | 사진+영상 합친 벽 3D (빈 곳 채움) 회전 |
| `figures/bkred_hold_shapes_all.png` | 홀드별 3D 모양 모음 |
| `figures/bkred_blender_parts.png` | Blender 에서 홀드 부품 확인 |
| `figures/bkred_gif_check_merged.png` | 합친 모델 확인 장면 |
| `docs/3D모델링_정리_1102.md` | 1102 암장 3D 모델링 정리 문서 |
