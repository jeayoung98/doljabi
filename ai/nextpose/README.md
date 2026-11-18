# nextpose — 다음 자세 추천 판정 엔진·평가 코드

Jira: S15P31A203-271 (엔진), 272 (홀드 힘방향 연동), 273 (2수 탐색·라벨 평가), 344 (LOPO 평가).
이 폴더는 분석 폴더의 `analysis/tools/eval` 사본이다. 아래 명령의 `tools\eval\` 은 이 폴더를 가리키고, 첫 인자는 분석 폴더(`.` = `analysis`)다.
데이터(영상, poseFrames, contacts, holdmaps, 신체값 `climbers.csv`, `pose_prior.json`)는 커밋하지 않는다. `pose_prior.json` 이 없으면 엔진은 옛 신장률 기준으로 돈다.
한 문제·한 사람·한 자세에서 **닿는 홀드 → 자세 후보 → 물리 판정**을 하고, 그 판정을 실제 등반 영상으로 채점한다.

## 흐름

```
poseFrames/ + contacts/ + holdmaps/ + inventory/
        │
        ▼  stance_corpus.py      성공 영상 → 자세 구간(네 손발 홀드 + 골반·기울기·어깨) → 한 손발 무브
        │                        검수(stances_review.csv)를 반영하고, 같은 자세의 조각을 병합
        ▼
  stance/corpus_stances.csv, corpus_moves.csv
        │
        ├─ review_sheets.py / review_server.py / review.bat   사람 검수 (맞음·틀림·홀드 수정) → stances_review.csv
        │
        ├─ eval_success.py      무브마다: 실제 다음 홀드가 후보에 있나, 실제 자세를 그 자리에서 판정하면 통과하나,
        │                       허용 골반과 실제 골반 거리, 후보 수  →  eval_success[_anyhold].csv, *_summary.txt
        │
        └─ show_moves.py        무브마다 그림(이동 전·후 프레임 + 모델 패널) + index.html 갤러리  →  stance/show/

  stance_search.py              엔진. 위 스크립트들이 import 해서 쓴다. 단독 실행도 가능
  batch_failures.py             실패 자세(failures/*.json) 전체에 엔진 실행 → batch_failures.csv, batch_summary.txt
```

## 파일별 역할

| 파일 | 하는 일 | 입력 | 출력 |
|---|---|---|---|
| `stance_search.py` | 엔진. 신체값으로 손발별 도달 홀드, 한 손발 이동 후보(`--all-stances` 면 네 손발 조합), 운동학(골반 격자 탐색) + 2D 정적 평형(홀드 계수 원뿔, LP) 판정. `--demo` 자체 검사 | holdmaps, climbers.csv, `holds/<G>_coeffs.json` | `stance/<G>/*_moves.csv`, `_stances.csv`, `_overlay.jpg` |
| `stance_corpus.py` | 자세 구간 코퍼스. 접촉 구간 → 빈 곳 채우기(멈춘 손발 근처 루트 홀드, 이전 홀드 유지) → 0.5초 이상 구간 → 검수 반영 → 조각 병합 → 무브 | poseFrames, contacts, holdmaps, inventory, failures, `stance/review/stances_review.csv` | `stance/corpus_stances.csv`, `corpus_moves.csv`, `corpus_summary.txt` |
| `review_sheets.py` | 자세 구간마다 영상 프레임 + 배정 홀드 그림(표시본·원본) | corpus_stances.csv, `../IMG_*.MOV` | `stance/review/img/<no>.jpg`, `<no>_raw.jpg`, `stances_review.csv` |
| `review_server.py` | 브라우저 검수 UI(localhost:8765). 답은 즉시 CSV 저장, "코퍼스에 반영" 버튼이 `stance_corpus.py` 실행 | 위 결과 | `stances_review.csv` |
| `eval_success.py` | 확정 무브(네 손발 확정, `--verified` 면 검수된 것만) 평가 | corpus_moves.csv, holdmaps, coeffs | `stance/eval_success*.csv`, `*_summary.txt` |
| `fit_pose.py` | 자세 맞춤. 실제 MediaPipe 관절에 가장 가까운 모델 자세(골반·기울기·팔다리 굽힘각 7개)를 손발은 홀드에 붙인 채로 최적화. 팔꿈치·무릎 오차(기본 굽힘 vs 맞춤)와 굽힘각 통계 | corpus_moves.csv, poseFrames, holdmaps | `stance/fit_pose.csv`, `fit_pose_summary.txt` |
| `show_moves.py` | 평가 결과 그림과 갤러리. after 패널은 `fit_pose.csv`가 있으면 맞춘 자세를 그림 | 위 + 영상 | `stance/show/*.jpg`, `index.html` |
| `batch_failures.py` | 실패 자세 일괄 실행(실제 다음 홀드 후보 포함률, 후보 수) | failures, holdmaps | `stance/batch_failures.csv`, `batch_summary.txt` |
| `photo_candidates.py` | **사진 한 장 → 후보 동작.** YOLO 홀드 + GrabCut 윤곽, MediaPipe 포즈(1장), 몸통 길이로 스케일, 손발 아래 루트 홀드로 자세 추정, 엔진 실행, 추천 1순위 자세 그림 | 사진, 키·윙스팬·몸무게 | `stance/photo/<사진>_candidates.jpg`, `_moves.csv`, `_holds.json`, `_coeffs.json` |

| `pose_video.py` | 새 영상 → `pose/full/<stem>.npz` + `poseFrames/<stem>.json` (MediaPipe full, VIDEO 모드, 15fps, `tools/pose/post.py` 후처리) | 영상 | poseFrames |
| `new_problem.py` | **10/26 형식 문제 등록.** 벽 사진 + COCO 홀드 라벨 + 홀드 모델 결과(`pull8`/`push8`) + 사선 영상 → holdmap(사진 좌표, 몸통으로 스케일), coeffs(8방향 엔진 규약으로 변환), contacts(영상→사진 호모그래피 `H`, 접촉 구간), inventory 행, 정합 확인 그림 | 사진, 라벨, 결과 json, poseFrames | `holdmaps/<G>.json`, `holds/<G>_coeffs.json`, `contacts/<stem>.json`, `contacts/<stem>_align.jpg`, `inventory/groups/<G>_wall.jpg` |
| `plan_tree.py` | **2수 탐색.** 한 자세에서 한 손발 이동 전부(1수) → 각 끝 자세에서 다시 전부(2수). 가지치기 없음(되돌림만 표시). 실제 경로 위치·순위, 1수별 그림(끝 자세 스켈레톤 + 2수 화살표), index.html | holdmaps, coeffs, climbers.csv | `stance/<G>/plan/tree.csv`, `plans.csv`, `summary.txt`, `overview.jpg`, `d1_*.jpg`, `index.html` |
| `plan_rank.py` | 2수 계획을 기준 여러 개(안정성 / 손 접촉점 높이 / 골반 상승 / 혼합)로 다시 순위 매기고(이동 중 조건 제외, 양쪽 끝 margin ≥1 관문) 실제 경로 순위 비교. 1수 30개 스켈레톤 격자, 기준별 상위 계획 스켈레톤 격자 | plan/tree.csv, plans.csv | `plan/rank.txt`, `rank.csv`, `d1_grid.jpg`, `top_<기준>.jpg` |
| `calib_yaw.py` | 실제 손 무브마다 "이동 중 3점 자세"가 통과하는 데 필요한 최소 요(yaw) 허용치를 이분 탐색 → `DYN["yaw"]` 보정 근거 | corpus_moves.csv | `stance/calib_yaw.csv`, `calib_yaw.txt` |
| `label_sheet.py` | 특이도 검증용 블라인드 라벨 시트. 2수 트리에서 후보 N개를 모델 등급별로 층화 추출해 **시작 \| 1수 후 \| 2수 후** 패널 타일(빨간 테두리 = 옮긴 홀드) + 가능/불가(관절)/불가(힘)/모름 버튼 HTML(모델 판정 숨김, 답은 localStorage, CSV 내보내기) | plan/tree.csv | `plan/label/{tiles, labels.csv, index.html}` |
| `label_eval.py` | 사람 라벨(`labels_filled.csv`, `n*` 는 전부 불가) vs 모델(끝 margin≥1 / 등급 ok) 혼동행렬·정밀도·재현율·특이도, 오탐·미탐 목록 | labels.csv, labels_filled.csv | 표준 출력 |
| `pose_prior.py` | **자세 사전분포.** 코퍼스의 네 손발 확정 자세(실제 골반·기울기)에서 손·발 신장률 d/L, 세로 dy/L, 가로 dx/L, 기울기의 중앙값·MAD → `tools/eval/pose_prior.json`(엔진이 import 때 읽어 `comfort`·`zmax` 에 씀). `--compare` 는 실제 자세마다 옛 기준 vs 사전분포로 고른 골반의 실제 골반 오차 | corpus_stances.csv, holdmaps, climbers.csv | `tools/eval/pose_prior.json`, `stance/pose_prior.txt` |
| `force_diagram.py` | 자세 하나의 접촉점·윤곽 법선·LP 가 배정한 힘(평면·수직)·관절 토크 사용률·무게중심 그림 | holdmaps, coeffs | `plan/label/force/<tag>.jpg`, `index.html` |
| `coeff_ablation.py` | 한 문제의 확정 무브마다 계수표 여러 개(모델 8방향 × 발 배율, 유형 기본, 전부 저그)로 후보 수·통과 수·실제 무브 등급·순위 비교 | corpus_moves.csv, holdmaps, coeffs | `stance/<G>/coeff_ablation.csv` |

## 홀드 계수 (`holds/<G>_coeffs.json`)

**8방향 형식(10/26~)**: 홀드에 `pull8`, `push8` (각 8개, 엔진 방향 0°=오른쪽 → 45° 간격 반시계, 값 0~1, "홀드가 몸에 주는 힘")가 있으면 아래 원뿔 대신 쓴다. 손 pull: `pull8` × 악력(kgf, `climbers.csv` 악력(선택); 없으면 × `CAP_BW` 체중), 손 push: × 체중, 발: push × `FOOT8` × 체중. 홀드 모델 결과(`D DL L UL U UR R DR`, 화면 기준, 손발이 홀드에 주는 힘)는 `new_problem.py`가 변환한다.

홀드마다 `type`(jug·crimp·pinch·sloper·pocket·volume·unknown), `dir_deg`(홀드가 몸에 줄 수 있는 힘 방향, 90=위 0=오른쪽 270=아래),
`half_angle`(힘 원뿔 반각), `cap`(체중 배수 상한). 유형만 적으면 `stance_search.DEFAULT_BY_TYPE` 기본값(팀 synth v1.2 표). 첫 실행 때 전부 `unknown`(저그 취급)으로 템플릿이 생긴다.
**홀드 유형·당김 방향 모델의 출력이 들어갈 자리.** unknown 이면 정역학이 거의 거르지 못한다.

## 모델 단순화 (코드의 `ponytail:` 주석)

- 정역학은 3D: 힘 원뿔(벽 평면) + 벽 수직 힘(발은 벽이 밀어냄, 손은 `pull`만큼 당김). 무게중심이 벽 앞 18cm에 있어 생기는 벗겨짐 모멘트를 손이 당겨 막아야 한다. 발만으로는 못 버티고, 한 손이 발 바깥에 있으면 반도어. 관절 토크 없음, 골반–벽 거리 고정 → 판정기 v2 과제
- 접촉점 = 홀드 모델이 표시한 그립 변(`used_edges`, 걸림면/마찰면) 위의 **쓸 수 있는** 점. 발: 가장 가까운 윗면 점. 손(v9): 걸림면(법선 반대쪽에서) 또는 위를 향한 마찰면만; 도달·그림은 홀드 계수로 위쪽 힘이 가장 큰 점, 정역학은 후보 최대 3개 중 margin 최대(`hand_options`); 그림은 정역학이 고른 점(`chosen_grips`). 발 힘은 마찰 원뿔 `FOOT_MU` 0.7 안. 표시가 없는 홀드(10/20 문제)는 손 = 윤곽 전체, 발 = 윗면
- 도달 범위 = 곧게 편 팔·다리의 15~97%. 발은 골반보다 다리 길이의 60% 위까지, 손은 골반 아래 팔 길이의 30%까지
- 신체 비율: 몸통 0.337·키(팀 측정), 어깨 반폭 0.129, 골반 반폭 0.095, 다리 0.55, 팔 = (윙스팬 − 어깨폭)/2
- 골반 격자 5cm, 기울기 ±25° 5단계. 판정은 도달 가능한 골반 중 **실제 자세 분포(`pose_prior.json`)에 가까운 10개**에서 margin 최대, 그림의 골반은 그중 통과하는 가장 자연스러운 것
- 코퍼스 빈 곳 채우기는 규칙. 자동 배정 정확도는 사람 검수 기준 손 52%·발 64% (2026-10-27, 124개)

## 자주 쓰는 명령

```bash
tools\.venv\Scripts\python.exe tools\eval\stance_search.py . G01 --from-failure IMG_0485 --all-stances
tools\.venv\Scripts\python.exe tools\eval\stance_corpus.py .
review.bat                                   # 검수 UI
tools\.venv\Scripts\python.exe tools\eval\eval_success.py . --verified
tools\.venv\Scripts\python.exe tools\eval\show_moves.py . --verified     # 그림 → stance\show\index.html
tools\.venv\Scripts\python.exe tools\eval\batch_failures.py .
```
