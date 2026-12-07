# 11/02 공개 3D 데이터 조사·암장 벽 3D 추출

## 공개 3D 홀드·벽 데이터셋 조사와 직접 확인 결과

- 지라: S15P31A203-303
- Kilter·MakiAi·setrsoft·remeshy 등 공개 데이터 확인 결과와 뷰어
- 노션: [공개 3D 홀드·벽 데이터셋 조사와 직접 확인](https://app.notion.com/p/40e239a7dca78158a702ff324e7bf18a)

| 파일 |
| --- |
| `외부데이터_README.md` |
| `results/외부데이터_확인/3d_wall_front.jpg` |
| `results/외부데이터_확인/3d_wall_oblique.jpg` |
| `results/외부데이터_확인/kilter_layout_top_climb.jpg` |
| `results/외부데이터_확인/kilter_viewer.html` |
| `results/외부데이터_확인/kilter_viewer_screenshot.jpg` |
| `results/외부데이터_확인/makiai_wall_views.jpg` |
| `results/외부데이터_확인/model_viewer.html` |
| `results/외부데이터_확인/setrsoft_holds_sheet.jpg` |

## 11/2 방문 암장 샘플 벽 3D 모델 추출 실험

- 지라: S15P31A203-302
- 홀드 자르기·분할·들어올리기, 벽 메시 뷰어, 서버 실행 스크립트

| 파일 |
| --- |
| `scripts/mesh3d/hold_crops.py` |
| `scripts/mesh3d/hold_segment.py` |
| `scripts/mesh3d/hold_select.py` |
| `scripts/mesh3d/hold_shape.py` |
| `scripts/mesh3d/hold_lift.py` |
| `scripts/mesh3d/embed_viewer.py` |
| `scripts/mesh3d/make_viewer.py` |
| `scripts/mesh3d/make_mesh_viewer.py` |
| `scripts/mesh3d/wall3d.html` |
| `scripts/mesh3d/wall3d_mesh.html` |
| `scripts/mesh3d/run_server.sh` |
| `scripts/mesh3d/run_rest.sh` |
| `scripts/mesh3d/run_video3.sh` |

## 그림·화면 모음 (포트폴리오용)

| 파일 | 내용 |
| --- | --- |
| `figures/bkred_wall_rotate.gif` | 검정·빨강 벽 첫 3D 회전 |
| `figures/bkred_holds_final.png` | 영상 3D 에서 색으로 분리한 홀드 |
| `figures/bkred_segment_overview.png` | 사진 분할 기반 홀드 분리 |
| `figures/bkred_gif_check.png` | 사진 40장 3D 복원을 여러 각도에서 확인 |
| `figures/colmap40_ortho.png` | 사진 40장 COLMAP 정면 정사영 |
| `figures/video_ortho.png` | 영상 COLMAP 정면 정사영 |
| `figures/reg_check.png` | 사진 모델 ↔ LiDAR 정합 확인 |
| `figures/video_reg_check.png` | 영상 모델 ↔ LiDAR 정합 확인 |
| `figures/polycam_front_height.png` | LiDAR(Polycam) 벽 정면 높이 |
| `figures/polycam_local_relief.png` | LiDAR 국소 돌출 (홀드 후보) |
| `figures/polycam_views.png` | LiDAR 모델 여러 시점 |
