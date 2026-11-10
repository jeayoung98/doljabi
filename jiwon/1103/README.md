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
