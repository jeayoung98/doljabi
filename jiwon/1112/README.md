# 11/12 시뮬 전달 4번 벽 · 실측과 비교 · 모서리 자동 추출(기각) · 홀드 모양 맞추기

- 지라: S15P31A203-462 (정리) · 노션: 11/12 페이지 없음
- "4번 벽" = 01 벽의 홀드 모양을 받은 3D(Tripo)·새로 만든 모양으로 골라 놓은 벽. 1번 = 우리 3D

## 1. 시뮬 담당에게 4번 벽 전달 (1판 → 2판)

- 전달 형식과 필드 설명: `docs/시뮬전달_데이터명세.md`, 하루 정리 `docs/시뮬준비_정리_1112.md`
- 2판 인수인계: `docs/HANDOVER_wall4_v2.md` (빨강 문제, 홀드 84개). 홀드 이름 그림 `results/bkred/4번벽_홀드이름_주하전달v2.png`
- 추가분 2 (`addendum2_clip.py`, `wallclip.py`): 높이를 맞추려고 벽 속으로 민 조각에서 **벽 위로 올라온 부분만** 남김 → `docs/HANDOVER_ADDENDUM_2_clip.md`

## 2. 모양이 실제와 얼마나 다른가 (`check_mesh_vs_real.py`, 11/13 폴더)

원본 점 구름(231만 점)과 홀드 메시를 1cm 칸마다 비교 → `docs/mesh_vs_real_1112.md`, `results/bkred/mesh_vs_real.csv`, 단면 그림 `results/bkred/check_mesh_vs_real_sections.png`

- 받은 3D 홀드 43개의 높이 차 가운데값 **+4.0cm** (대부분 실측보다 두꺼움), 눈에 띄게 다른 것 35개
- 실제 홀드는 가장자리가 벽으로 완만히 내려가는데 받은 조각은 수직 옆면 → 옆면·윗면 넓이와 기울기, 돌출이 달라짐
- 결론: 받은 3D 는 "모양의 종류"만 믿고, 크기·높이는 점 구름에 맞춰야 함 → 3장, 11/13 의 `model_from_cloud.py`

## 3. 모서리 자동 추출 → 사람 검수와 안 맞아 기각

- `edges4.py`: 두 면이 만나는 모서리와 그걸 감아 당기는 방향을 메시에서 자동으로 (`zip_edges4.py` 로 추가분 1 전달 → `docs/HANDOVER_ADDENDUM_1_edges.md`)
- `edges_quiz_build.py` → `tools/edges_quiz.html`: 자동 판정을 사람이 맞다/틀리다로 검수하는 퀴즈
- 검수 결과 메시 모양 오차(2장) 때문에 자동 모서리가 사람 판단과 맞지 않아 **기각**. 사람이 입구만 긋는 방식(11/13)으로 바꿈

## 4. 홀드 모양 맞추기 도구와 스크립트

| 무엇 | 파일 |
| --- | --- |
| 홀드별 후보 모양(우리 3D·받은 3D·새로 만든 것)을 같은 자리에 놓고 고르기 | `tripo_candidates.py` → `../1113/tools/compare3d.html` |
| 받은 3D 조각을 부분별로 칠해 나누기 | `tools/paint.html`, `paint_export.py` |
| 4번 벽 홀드를 1번의 크기·간격에 맞추기 / 얼마나 비슷한지 재기 | `fit_to_ours.py`, `check_vs_ours.py` |
| 사진을 벽 면에 펴서 자리 맞추기 | `photo_fit_plane.py`, `photo_fit_left.py` |
| 새 오른쪽 벽 GLB 로 오른쪽 판 다시 구성 | `glb_right_parts.py`, `glb_right_build.py`, `fit_piece_cloud_r21.py`, `rebuild_volume_planes.py` |
| 작은 홀드·버킷 새로 만들기 (사진 기준) | `model_blob.py`, `model_bucket.py` |
| 테이프 띠 떼기, 잘린 옆면 메우기 | `cut_strip.py`, `fix_open_side.py` |
| 3D 편집기 서버·화면 | `outline_server.py`, `tools/problem_viewer3d.html`, `tools/outline_tool.html` |

점 구름 비교 그림 (`results/tripo_check/`): 홀드마다 [점 구름 | 받은 3D | 맞춘 뒤] 단면.
이날 배운 것: **사진만 보고 지은 모양은 크기·높이가 틀린다** (H080 을 10.5cm 상자로 지었는데 실측은 7cm 껍데기) → 새로 만들 땐 점 구름 단면과 꼭 겹쳐 본다.
