# 돌잡이

떨어진 자리에서 나에게 맞는 다음 동작을 알려주는 AI 클라이밍 코치

SSAFY 자율 프로젝트 · 팀 원동던 (A203)

10/25부터 앱·서버 배포를 멈추고 **다음 자세 추천 R&D** 만 한다. 이 저장소는 실험 저장소다.
그전의 안드로이드 앱, 메인 서버, 인프라 코드는 태그 `service-final` 에 있다 (`git checkout service-final`).

## 폴더

| 폴더 | 내용 |
|---|---|
| `src/` | 서로 import 하는 코드. `knn.py`(데이터 로딩·채점·kNN 기준선), `tf_curve.py`(트랜스포머 후보 모델), `coarse_check.py`(거친 물리 판정), `eff_rank.py`(효율 순위) |
| `dataprep/` | 데이터 만들기. `label_pose.py`(스켈레톤 추출), `build_table.py`(학습표), `group_problems.py`·`make_test_v2.py`(테스트 v2), `movefilter/`(동작 거르기·라벨 시트) |
| `experiments/<MMDD_이름>/` | 한 번 돌리고 결과를 남기는 스크립트. `src/` 를 import 한다. 자세한 기록은 [experiments/README.md](experiments/README.md) |
| `tools/holdclick/` | 문제 홀드 클릭 도구 |
| `data/splits/` | 고정 분할 사본(test 영상 목록, 문제 묶음, 문제 홀드). 바꾸지 않는다. 예외: `test_v2_excluded.txt`(학습에서 빼는 영상)는 새 영상이 테스트 문제와 겹치면 `dataprep/check_leak.py --apply` 로 늘린다 |
| `ai/sim2/` | 2번 채점 시뮬(캡슐 몸 + 정적 힘 평형). 다음 동작 후보가 3D 벽에서 물리적으로 가능한지 판정. 시작은 [ai/sim2/HANDOVER.md](ai/sim2/HANDOVER.md). 벽 데이터·재영님 입력·뷰어·서버 결과 포함 |
| `jiwon/<MMDD>/` | 박지원 날짜별 실험(홀드 분석, 벽 3D, 다음 자세). [jiwon/README.md](jiwon/README.md) |
| `docs/` | 서비스 때 문서. 갱신하지 않는다 |

영상, npz, csv, pkl, 모델 가중치는 커밋하지 않는다(`.gitignore`). 데이터는 실행 폴더(`run/`)에 둔다.

## 실행

`src/`, `experiments/` 의 스크립트는 데이터 파일을 현재 폴더에서 읽는다. 그래서 데이터가 있는 `run/` 폴더에서 실행하고,
`src/` 는 `PYTHONPATH` 로 준다. `data/splits/` 의 파일은 `run/` 에 복사해 둔다.

```bash
R=<repo>
cd <run 폴더>                                   # moves.npz, moves.csv, out/, data/splits 의 파일들
python $R/src/knn.py                            # kNN 기준선
python $R/src/tf_curve.py                       # 트랜스포머 후보
python $R/src/eff_rank.py                       # 효율 순위
PYTHONPATH=$R/src python $R/experiments/1110_coarse-eval/eval_coarse.py
```

`dataprep/`, `tools/` 의 실행 방법은 각 파일 맨 위 주석과 `dataprep/movefilter/README.md` 에 있다.

## 실험 목록

| 날짜 | 실험 | 결과 | 코드 | Jira |
|---|---|---|---|---|
| 11/04 | 동작 거르기 | 2,344개 → 1,132개(영상 91개) | `dataprep/movefilter/` | 346 |
| 11/06 | 라벨 장면 스켈레톤·학습표 | 영상 112개, 동작 1,309개, ok 849개 | `dataprep/label_pose.py`, `build_table.py` | 346 |
| 11/06 | kNN 기준선(문제 홀드 영역 기준) | hit@1 0.15, hit@3 0.30, hit@10 0.38 | `src/knn.py` | 351 |
| 11/09 | 테스트 v2(문제 단위로 뺌) | 575줄, 영상 42개 | `dataprep/make_test_v2.py` | 372 |
| 11/09 | 트랜스포머 후보 | 1위 0.35, 3위 안 0.60, 10위 안 0.76 (kNN 10위 안 0.54) | `src/tf_curve.py` | 372 |
| 11/09 | 트랜스포머 변형(kNN 섞기, 거리별 모델, 되돌아가기) | 섞기·거리별은 오차 범위 안이라 쓰지 않음 | `experiments/1109_tf-variants/` | 372 |
| 11/10 | 거친 물리 판정 | 실제 동작 2,692개 중 99.7% 통과 | `src/coarse_check.py`, `experiments/1110_coarse-eval/` | 372 |
| 11/10 | 효율 순위 | 1위 추천이 실제보다 더 쉬움 38%·비슷 52%·더 힘듦 10%, 실제만큼 나아감 90% | `src/eff_rank.py` | 372 |
| 11/10 | 후보 검토 페이지 | 못 맞힌 줄, 실제·트랜스포머·효율 비교 그림 | `experiments/1110_candidate-review/` | 372 |
| 11/10 | 발 떼기 구분 | 손 하나가 옮겨 가는 동안 한 발만 뗀 동작 224개(8.3%). 트랜스포머는 새로 떼는 발 32개 중 3개만 맞히고 72개에 잘못 붙임 | `src/knn.py`(`flag_feet`), `experiments/1110_foot-off/flag_stats.py` | 388 |
| 11/10 | 발 떼기 예측 모델 | AUC 0.73, 고른 것 중 28% 맞음(무작위 9%). 홀드 위치·자세를 넣어도 같음. 추천에 붙이기에는 부족 | `experiments/1110_foot-off/foot_off.py` | 388 |
| 11/10 | 학습표 영상 227 → 241개 | 동작 2,692 → 2,886개. 새 영상 3개는 테스트 문제와 겹쳐 학습에서 뺌. 후보 10위 안 0.76 그대로 | `dataprep/label_pose_local.py`, `dataprep/check_leak.py` | 388 |
| 11/10 | 열거 후보(홀드 전부 나열, 트랜스포머는 점수만) | 테스트 v2 10위 안: 잡은 홀드 기준 0.77 → 0.86, 문제 홀드 전부 기준 0.68 → 0.80. 오른 것은 홀드 도착뿐. 가설 20 → 40개는 0.77 → 0.73 / 0.68 → 0.70 이고 3위 안이 떨어져 쓰지 않음 | `experiments/1111_efficiency-from-data/cand_recall.py`, `cands_enum.py` | 390 |
| 11/10 | 벽 짚기 후보 | 벽 도착 51줄: 발 전용 목록 10위 안 0.47. 홀드 목록에 섞으면 전체 10위 안 0.86 → 0.74 라 섞지 않음 | `experiments/1111_efficiency-from-data/wall_recall.py` | 390 |
| 11/10 | 긴 목록에 효율 식, 순서 학습 | 후보 27개에 효율 식을 쓰면 1위가 2.2 팔길이 동작이 되고 실제 동작 3위 안 0.12. 사람 선택으로 학습한 순서는 트랜스포머 순서와 같음(3위 안 0.65 vs 0.67). 쓰지 않음 | `experiments/1111_efficiency-from-data/eff_pool.py`, `rank_learn.py`, `eff_feats.py` | 390 |
| 11/11 | 효율 신호 진단(가치 모델 가능성) | 같은 문제 완등 시도끼리 시간 차이 39%. 자세가 탑까지 남은 시간을 "탑까지 거리" 이상으로 설명하는 몫 0. 가치 모델을 만들지 않음 | `experiments/1111_efficiency-from-data/value_diag.py` | 390 |
| 11/11 | 도착 자세 예측(MLP, 관절 25개) | 테스트 v2 중 자세를 믿을 수 있는 311줄. 몸 관절 오차 0.21 팔길이(몸이 그대로라고 가정 0.45, kNN 0.34) | `experiments/1111_next-pose/next_pose.py` | 393 |
| 11/11 | 자세 출력을 후보 트랜스포머에 합치기 | 후보 10위 안 0.75 → 0.76(시드 차이 안). 자세 오차 0.24 로 따로 둔 MLP(0.21)보다 나빠 쓰지 않음 | `experiments/1111_next-pose/tf_pose.py` | 393 |
| 11/11 | 후보마다 도착 자세 붙이기 | 311줄, 후보 2,561개. 실제 동작과 일치한 후보 188줄에서 오차 0.18(그대로 가정 0.38). 나머지 후보는 정답이 없어 점검만 함 | `experiments/1111_next-pose/cand_pose.py` | 393 |
| 11/11 | 벽 짚기 채점 재확인 | 테스트 v2 벽 도착 51줄. 발 벽 후보 5개가 실제 지점에서 0.3 / 0.5 / 0.8 팔길이 안에 있는 줄 0.35 / 0.55 / 0.73(무작위 0.04 / 0.10 / 0.25), 10개 0.49 / 0.77 / 0.82. 기준값(0.3)은 바꾸지 않음 | `experiments/1111_wall-candidates/wall_score.py` | 399 |
| 11/11 | 벽 지점을 자세 모델에서 얻기 | 벽 도착 134개(영상 단위 5번 나눔): 실제 지점과 중간값 0.67 팔길이(발이 그대로라고 가정 1.00). 지점 하나로는 후보 5개를 대신하지 못해 쓰지 않음 | `experiments/1111_wall-candidates/wall_foot.py` | 399 |
| 11/11 | 발 벽 선택지 10개를 후보 목록 옆에 붙임 | 트랜스포머 상위 10개는 그대로. 한 손발 → 벽 0.13 → 0.65(반경 0.5 면 0.96), 전체 0.76 → 0.79(0.81). 거친 물리 판정은 벽 지점의 1.1%만 거름 | `experiments/1111_wall-candidates/cands_wall.py` | 399 |
| 11/11 | 홀드 조건: 그 사람이 쓴 홀드 → 문제의 홀드 전부 | 같은 모델, 테스트 v2 575줄. 10위 안 0.76 → 0.68(점 기준). 학습 줄 0.75 대 테스트 0.76 이라 과적합은 아님 | `src/knn.py`(`HOLDS_ALL=1`), `experiments/1112_precision-review/route_cands.py` | 437 |
| 11/11~12 | 후보 정밀도 사람 판정 | 자세 25개, 판정자 1명. 문제의 홀드 전부 조건: 후보 정밀도 0.67, 1위 0.56, 3위 안에 쓸 만한 동작 0.84, 벽 선택지 0.55, F1 0.68. 쓴 홀드만 조건: 0.71 / 0.80 / 0.96 / 0.50, F1 0.74 | `experiments/1112_precision-review/prec_review.py`, `prec_compare.py` | 437 |
| 11/12 | 한 홀드에 후보 하나 (**후보 합치는 기본 규칙 변경**) | 상위 3개에 같은 홀드가 두 번 있는 줄 9.7% → 0%. 10위 안: 홀드 기준 0.81 / 0.75(쓴 홀드 / 문제 홀드 전부) 그대로, 점 기준은 0.76 → 0.72, 0.68 → 0.65. `DEDUPE=point` 가 이전 규칙 | `src/knn.py`(`dedupe`, `same_spot`), `src/tf_curve.py`(`tf_cands`, `rank_split(hold=True)`), `experiments/1112_precision-review/dedupe_test.py`, `adopt_dedupe.py` | 437 |
| 11/13 | 후보 10개 예산에서 홀드·벽 배분, 조건부 벽 선택지 | 테스트 v2 575줄, 시드 0, 홀드 기준·벽 반경 0.3. 예산을 맞추면 전체 이득 없음: 기준선 0.810, 가장 좋은 배분(트랜스포머 전부 + 빈칸만 벽) 0.817, 7+3 은 0.809(벽 줄 0.47 → 0.65, 나머지 줄 0.844 → 0.824). 조건부로 켜도 전체 0.81~0.82 그대로(점수 AUC 0.67). 쓰지 않음. 예산 없는 벽 10개(0.840)는 그대로 둠 | `experiments/1113_wall-budget/wall_budget.py` | 438 |
| 11/13 | 홀드 토큰 가림(모델이 홀드 위치를 쓰는가) | **테스트 v2 아님**: 학습 영상 중 문제 묶음이 있는 139개를 문제 단위 5번 나눔, 1,630줄, 홀드 기준 10위 안. 문제 홀드 전부 조건: 홀드 토큰 있음 0.708, 처음부터 없이 학습 0.618(차이 −0.090, 구간 −0.112 ~ −0.066). 쓴 홀드 조건: 0.752 대 0.623(−0.129). 모델은 홀드 토큰을 쓰지만 홀드 없이도 10위 안의 83~87% 가 나온다 | `experiments/1113_hold-ablation/hold_ablation.py` | 439 |
| 11/13 | DeepSets 비교(attention 의 몫) | **테스트 v2 아님**: 439 와 같은 문제 단위 5번 나눔 1,630줄, 홀드 기준, 나눔마다 시드 2개. 인코더만 DeepSets 로 바꿈(파라미터 202,201 대 트랜스포머 153,817). 문제 홀드 전부 조건 1위 / 3위 안 / 10위 안: 트랜스포머 0.312 / 0.565 / 0.706, DeepSets 0.275 / 0.517 / 0.632, 홀드 없음 0.207 / 0.485 / 0.618. 10위 안 차이 −0.075(구간 −0.092 ~ −0.056). 홀드 토큰이 보탠 몫 중 DeepSets 가 지킨 비율은 1위 0.65, 10위 안 0.15 | `experiments/1113_deepsets/deepsets.py` | 440 |
| 11/13 | 거친 물리 판정의 구분력(사람 판정과 대조) | 판정자 2명, 자세 25개. 첫 판정자 369장(쓸 만함 243, 애매 93, 아님 33), 두 번째 판정자 161장(아님 34). 두 사람의 "아님"은 일치하지 않음(kappa 0.00)이고 두 번째 판정자의 아님에는 물리 값이 0.44~0.49. 이하 첫 판정자 기준: 지금 판정은 "아님" 33장을 하나도 거르지 않음(카드가 통과한 후보에서 뽑혔기 때문). "아님"의 사유를 다시 표시(29 / 33장): 물리 사유(닿지 않음·버틸 수 없음) 16, 댑만 4, 그 밖 9. 물리 사유 16장만 봐도 손 하중 0.64(0.48~0.78), 동작 길이 0.75. 홀드 후보 카드에서 아님 대 쓸 만함 AUC: 손 하중 0.62(0.50~0.73), 닿는 거리 여유 0.54(0.38~0.69), 동작 길이 0.73(0.55~0.86). 물리 값이 단순한 동작 길이보다 못 가름. 닿는 거리 한계를 0.8 배로 조이면 아님(홀드 후보) 23% 탈락·실제 동작 2.1% 탈락, 0.7 배부터는 실제 동작도 같이 떨어짐. 기준값은 바꾸지 않음 | `experiments/1113_physics-discrimination/phys_disc.py` | 441 |
| 11/13 | kNN·최근접 홀드 기준선을 같은 검증 세트로 | **테스트 v2 아님**: 439·440 과 같은 문제 단위 5번 나눔 1,630줄, 홀드 기준, 같은 후처리. 문제 홀드 전부 조건 1위 / 3위 안 / 10위 안: 최근접 홀드(학습 없음) 0.042 / 0.168 / 0.546, kNN 0.226 / 0.452 / 0.602, 트랜스포머 0.305 / 0.562 / 0.708. 트랜스포머 − kNN 10위 안 +0.106(구간 +0.074 ~ +0.134). 10위 안은 학습 없이도 0.55 가 나오고 차이는 앞 순위에서 큼 | `experiments/1113_knn-same-val/knn_val.py` | 442 |

박지원 실험의 목록과 결과는 [jiwon/README.md](jiwon/README.md) 에 있다.

### 새 실험을 넣을 때

1. `experiments/<MMDD_이름>/` 폴더를 만들고 스크립트를 넣는다.
2. 다른 실험이 import 하게 된 코드는 `src/` 로 옮긴다.
3. 결과 숫자를 위 표에 한 줄, 자세한 내용을 `experiments/README.md` 에 적는다. 안 된 실험도 적는다.

## 브랜치

```
develop                               통합 줄기 (GitLab 기본 브랜치)
feature/S15P31A203-{번호}-{설명}        작업 브랜치. develop 에서 따고 develop 으로 MR
master                                최종 제출 때 develop 을 합친다
```

- `develop`, `master` 에는 직접 push 하지 않는다.
- 배포가 없으므로 `release/*`, `hotfix/*`, `<part>/dev`, `<part>/jenkins` 는 쓰지 않는다.

## 커밋·MR

```
S15P31A203-{번호} type: subject
```

- type: `feat` `fix` `docs` `style` `refactor` `test` `chore` `config`
- MR 제목: `[S15P31A203-{번호}] 내용`

자세한 규칙은 [CLAUDE.md](CLAUDE.md) 와 노션의 [02. 깃 커밋 컨벤션](https://app.notion.com/p/3f8239a7dca78053986cee51455f8079), [03. 깃 브랜치 컨벤션](https://app.notion.com/p/3f8239a7dca78010929bd2e4f46f4a11)을 따른다.
