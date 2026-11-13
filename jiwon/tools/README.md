# 지원 제작 툴

라벨링·검수·3D 편집을 빠르게 하려고 직접 만든 브라우저 도구 24개입니다. 모두 HTML 파일 하나로 되어 있고,
일부는 작은 파이썬 서버와 같이 씁니다. 대표화면은 `screenshots/` 에 있습니다 (11/13, 그때 데이터로 띄워 캡처).

- 날짜 폴더(`../<MMDD>/`)에 있는 것이 그날 쓴 판이고, 이 폴더는 **마지막 판만 용도별로 모은 사본**입니다.
- 서버·데이터 경로는 원래 작업 폴더(ROOT = `scripts` 의 상위 폴더) 기준입니다. 아래 "띄우는 법"의 스크립트는 날짜 폴더에 있습니다.
- 라벨 시트(Apps Script) 주소와 팀 비밀번호는 `<배포ID>`, `SET_TEAM_SHEET_TOKEN` 으로 가렸습니다.

## 한눈에 보기

| 분류 | 도구 | 한 줄 설명 | 만든 날 |
| --- | --- | --- | --- |
| 1 홀드 라벨링 | [hold_labeler](#hold_labeler) | 사진을 올리면 AI 가 홀드를 미리 잡고, 사람은 유형만 고름 | 10/26 |
| | [hold_reviewer](#hold_reviewer) | 만든 라벨 JSON 을 다시 열어 검토·수정 | 10/27 |
| | [image-notes](#image-notes) | 현장 사진에 점 찍고 메모 → 노트 HTML 로 저장 | 10/26 |
| | [hold_notes](#hold_notes) | 노트 HTML(사진+메모)을 보면서 라벨링 | 10/27 |
| | [propagate_review](#propagate_review) | 다른 각도 사진으로 자동으로 옮긴 라벨을 맞다/틀리다로 검수 | 10/27 |
| | [hold_type_expert_quiz](#hold_type_expert_quiz) | 유형 기준을 클라이머에게 검증받는 퀴즈 | 10/26 |
| 2 힘 방향 라벨링 | [외곽선 힘 방향 (기본·단계 계수)](#force_outline) | 홀드 외곽선 위에 당기는 방향과 계수를 찍음 | 10/28 |
| | [힘 방향 검수](#force_review) | 1차 판단을 사람이 맞음/틀림/모르겠음으로 | 10/28 |
| | [3D 면 힘 방향 · 3D 겨냥도](#force_3d) | 같은 일을 3D 면으로 해 본 판 (보류) | 10/29 |
| 3 동작 라벨링 | [대표 동작 라벨러](#kf_labeler) | 영상에서 동작마다 대표 장면(시작·끝)을 찍음 | 11/03 |
| | [동작 시퀀스 라벨러](#seq_labeler) | 자동으로 나눈 동작 경계·손발·접촉을 검수 | 11/06 |
| 4 벽 3D 보기 | [wall3d · wall3d_mesh](#wall3d) | 복원한 벽 3D 를 브라우저에서 돌려 봄 | 11/02 |
| | [relief_viewer](#relief_viewer) | 벽에서 튀어나온 정도(돌출)를 색으로 | 11/03 |
| | [hold_editor](#hold_editor) | 3D 위에서 홀드를 나누고 합치기 | 11/03 |
| 5 시뮬 데이터 편집 | [outline_tool](#outline_tool) | 벽 정면에서 홀드 외곽선·문제 소속 고치기 | 11/10 |
| | [problem_viewer3d](#problem_viewer3d) | 3D 위에서 문제 나누기·홀드 그리기·입구 긋기 | 11/11 |
| | [match_tool](#match_tool) | 받은 3D 조각 ↔ 우리 홀드 짝 맞추기 (틀린그림 찾기처럼) | 11/11 |
| | [paint](#paint) | 받은 3D 조각을 부분별로 칠해 나누기 | 11/12 |
| | [compare3d](#compare3d) | 홀드마다 후보 모양을 나란히 놓고 고르기 | 11/12 |
| | [edges_quiz](#edges_quiz) | 자동으로 뽑은 모서리를 사람이 검수하는 퀴즈 | 11/12 |
| | [grips4](#grips4) | 문제 홀드에 입구(걸리는 턱)와 깊이 긋기 | 11/13 |

## 띄우는 법

| 서버 | 쓰는 도구 | 실행 (ROOT 에서) |
| --- | --- | --- |
| 홀드 라벨러 서버 | hold_labeler, hold_reviewer(`/review`), hold_notes(`/notes`) | `python scripts/hold_labeler.py --port 8766` ([1027/scripts](../1027/scripts)) |
| 전파 검수 서버 | propagate_review | `python scripts/propagate_review.py --port 8767` ([1027/scripts](../1027/scripts)) |
| 동작 라벨러 서버 | kf_labeler, seq_labeler | `python -X utf8 scripts/seq_labeler_server.py --port 8772` ([1103/scripts](../1103/scripts)) |
| 3D 편집 서버 | outline_tool(`/`), problem_viewer3d(`/3d`), match_tool(`/match`), paint·compare3d·grips4(`/tripo/…`) | `python -X utf8 scripts/mesh3d/outline_server.py --port 8776` ([1112/scripts/mesh3d](../1112/scripts/mesh3d)) |
| 없음 (파일 하나) | image-notes, expert_quiz, edges_quiz, 힘 방향 화면, 3D 보기 | 브라우저로 바로 열기. 힘 방향·3D 보기는 생성 스크립트가 데이터를 넣은 판을 만듦 |

---

## 1. 홀드 라벨링

### hold_labeler
`1_홀드_라벨링/hold_labeler.html` · 화면 제목 "홀드 유형 라벨링"

![](screenshots/hold_labeler.jpg)

- **왜**: 벽 사진 한 장에 홀드가 80개 안팎이라 외곽선부터 그리면 너무 느림
- **어떻게**: 사진을 올리면 서버가 홀드 검출(Mask R-CNN·SAM)과 유형 추천을 미리 해 둠 → 사람은 홀드를 클릭하고 유형 버튼만 누름. 외곽선 다시 그리기·점 추가·합치기 가능, 자동 저장
- **결과**: 우리 암장 사진 7장, 홀드 551개 검수본 (`../eda` 참고)

### hold_reviewer
`1_홀드_라벨링/hold_reviewer.html` · "홀드 라벨 검토"

![](screenshots/hold_reviewer.jpg)

이미 만든 라벨 JSON 을 사진 위에 겹쳐 띄우고 유형·외곽선을 고침. 다른 사람이 만든 라벨을 검토할 때 씀.

### image-notes
`1_홀드_라벨링/image-notes.html` · "사진 메모"

![](screenshots/image_notes.jpg)

현장에서 클라이머가 사진에 점을 찍고 "여기는 sloper" 처럼 메모를 남기는 도구. 결과를 사진+메모가 든 HTML 하나로 저장해 그대로 보낼 수 있음.

### hold_notes
`1_홀드_라벨링/hold_notes.html` · "노트 보며 홀드 라벨링"

![](screenshots/hold_notes.jpg)

image-notes 로 받은 노트 HTML 을 열면 메모 점이 사진 위에 번호로 뜨고, 그걸 보며 hold_labeler 와 같은 방식으로 라벨링.

### propagate_review
`1_홀드_라벨링/propagate_review.html` · "옮긴 라벨 검수"

![](screenshots/propagate_review.jpg)

같은 벽을 다른 각도에서 찍은 사진으로 정답을 자동으로 옮긴 결과(템플릿 매칭)를 한 장씩 보며 맞음/틀림만 누름. 라벨 수를 늘리는 데 씀.

### hold_type_expert_quiz
`1_홀드_라벨링/hold_type_expert_quiz.html` · "홀드 유형 검증 퀴즈"

![](screenshots/hold_type_expert_quiz.jpg)

유형 가이드가 클라이머 감각과 맞는지 확인하려고 만든 퀴즈. 기준 설명을 읽고 홀드 사진마다 유형을 고름.

## 2. 힘 방향 라벨링

템플릿(`*_template.html`)에 생성 스크립트가 문제 사진·홀드 데이터를 넣어 HTML 한 장을 만듭니다.
데이터가 든 완성판은 [1028/viewers](../1028/viewers), [1029/viewers](../1029/viewers), [1111/tools](../1111/tools) 에 있습니다.

<a id="force_outline"></a>
### 외곽선 힘 방향 (기본 · 단계 계수)
`2_힘방향_라벨링/outline_base_template.html`, `outline_layers_template.html` · 생성 `../1028/scripts/force_dir/outline_layers.py`

| 기본 | 단계 계수 |
| --- | --- |
| ![](screenshots/force_outline_base.jpg) | ![](screenshots/force_outline_layers.jpg) |

- 홀드 외곽선 위를 클릭해 "잡는 부분"을 찍으면 8방향 당기는/미는 힘 표가 바로 계산됨
- 단계 계수판은 면 높이·크기·잡는 깊이를 단계로 골라 계수에 반영
- 3D 벽 버전(11/11, 빨강 문제): ![](screenshots/force_outline_wall3d_P2.jpg)

<a id="force_review"></a>
### 힘 방향 검수
`2_힘방향_라벨링/review_template.html` · 생성 `../1028/scripts/force_dir/build_review.py`

![](screenshots/force_review.jpg)

자동 1차 판단(방향·근거)을 보여 주고 사람이 맞음/틀림/모르겠음과 메모를 남김.

<a id="force_3d"></a>
### 3D 면 힘 방향 · 3D 겨냥도 (보류)
`2_힘방향_라벨링/face3d_template.html`, `sketch3d_template.html` · 생성 `../1029/scripts/force_dir/face3d_build.py`

| 3D 면 | 3D 겨냥도 |
| --- | --- |
| ![](screenshots/force_face3d.jpg) | ![](screenshots/force_sketch3d.jpg) |

면마다 기울기·크기를 고르거나 홀드를 3D 로 스케치해 힘을 계산해 본 판. 보류하고 지금은 외곽선 방식을 씀.

## 3. 동작 라벨링 (다음 자세 추천 데이터)

<a id="kf_labeler"></a>
### 대표 동작 라벨러
`3_동작_라벨링/doljabi_kf_labeler.html` · "돌잡이 대표 동작 라벨러 v2"

![](screenshots/kf_labeler.jpg)

영상을 보며 동작마다 대표 장면을 찍고 결과를 팀 구글 시트로 보냄. 캡처는 시트 연결 전이라 사용법 창이 떠 있는 상태.

<a id="seq_labeler"></a>
### 동작 시퀀스 라벨러
`3_동작_라벨링/doljabi_seq_labeler.html` · "돌잡이 동작 시퀀스 라벨러"

![](screenshots/seq_labeler.jpg)

- 자세 추정으로 자동으로 나눈 동작(4,790줄)을 불러와 경계·움직인 손발·접촉(홀드/벽/허공)을 고치는 검수 화면
- 4명이 시트 하나로 나눠 검수 → 1,558개 완료 (`../eda` 의 동작 데이터 그림)
- 캡처는 시트 연결 전 화면 (설정·사용법)

## 4. 벽 3D 보기

<a id="wall3d"></a>
### wall3d · wall3d_mesh
`4_벽_3D_보기/wall3d.html`, `wall3d_mesh.html` · 데이터 `../1103/scripts/mesh3d` 의 export 스크립트

![](screenshots/wall3d_viewer.jpg)

COLMAP·LiDAR 로 복원한 벽을 cm 좌표로 띄우고 홀드 목록(번호·크기·돌출)을 옆에 보여 줌.

### relief_viewer
`4_벽_3D_보기/relief_viewer.html` · 생성 `../1103/scripts/mesh3d/make_relief_viewer.py`

![](screenshots/relief_viewer.jpg)

벽 평면에서 튀어나온 높이만 남겨 홀드 모양을 또렷하게 보는 화면.

### hold_editor
`4_벽_3D_보기/hold_editor.html` · 생성 `../1103/scripts/mesh3d/make_hold_editor.py`

![](screenshots/hold_editor.jpg)

자동으로 나눈 홀드를 3D 위에서 클릭으로 나누기·합치기·벽으로 돌리기.

## 5. 시뮬 데이터 편집 (3D 편집 서버 하나로)

### outline_tool
`5_시뮬_데이터_편집/outline_tool.html` · "홀드 외곽선 라벨러" (`/`)

![](screenshots/outline_tool.jpg)

벽 정면 정사영 위에서 홀드 외곽선을 고치고 문제(색)별로 묶음. 저장하면 서버가 3D 를 다시 자름.

### problem_viewer3d
`5_시뮬_데이터_편집/problem_viewer3d.html` · "문제 3D 편집" (`/3d`)

![](screenshots/problem_viewer3d.jpg)

3D 위에서 문제 나누기·새 문제 만들기, 외곽선 따서 새 홀드 그리기(D)·더하기(A)·벽으로(X)·합치기(M), 입구 긋기(G).

### match_tool
`5_시뮬_데이터_편집/match_tool.html` · "홀드 짝 맞추기" (`/match`)

![](screenshots/match_tool.jpg)

왼쪽 우리 벽 정면, 오른쪽 받은 3D(Tripo) 정면을 같은 자리에 놓고 짝을 클릭으로 묶음 (여러 개 ↔ 여러 개 묶음 가능).

### paint
`5_시뮬_데이터_편집/paint.html` · "조각 칠하기" (`/tripo/paint.html`)

![](screenshots/paint.jpg)

받은 3D 조각 하나에 홀드가 여러 개 붙어 있을 때 붓으로 칠해 부분을 나눔.

### compare3d
`5_시뮬_데이터_편집/compare3d.html` · "홀드 모양 고르기" (`/tripo/compare3d.html`)

![](screenshots/compare3d.jpg)

홀드마다 후보 모양(우리 3D·받은 3D·새로 만든 것)을 같은 자리에 2~4분할로 놓고 고름.

### edges_quiz
`5_시뮬_데이터_편집/edges_quiz.html` · "모서리 검수 퀴즈" (데이터 포함, 바로 열림)

![](screenshots/edges_quiz.jpg)

메시에서 자동으로 뽑은 모서리·당기는 방향 82개를 사람이 판정. 결과가 사람 판단과 안 맞아 자동 모서리 방식을 접는 근거가 됨.

### grips4
`5_시뮬_데이터_편집/grips4.html` · "입구 긋기" (`/tripo/grips4.html`)

![](screenshots/grips4.jpg)

문제 홀드에 손가락이 걸리는 턱의 양 끝을 클릭하고 깊이를 고름. 홀드 모양이 바뀌어 입구가 겉면에서 뜨면 빨간 꼬리표. 4번 벽 3판의 입구 68개를 이걸로 그음.
