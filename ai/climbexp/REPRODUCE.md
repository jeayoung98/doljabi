# 최종 결과 재현 안내 (다음 동작 추천과 루트 추천)

발표 슬라이드와 노션 "다음 동작과 경로 추천 최종 정리"에 나온 숫자를 다시 계산하는 방법입니다. 큰 자료는 팀 공용 GPU 서버에 있고, 이 폴더에는 코드와 작은 라벨만 있습니다. (2026-11-13 기준, climb-exp 6642525)

## 1. 자료 위치

| 자료 | 위치 | 크기 | 비고 |
|---|---|---|---|
| 코드 | 이 폴더 (`ai/climbexp/`) | | 서버의 `~/dolj/climb-exp-nm`도 같은 코드 |
| 가공된 학습 자료 (영상별 관절, 홀드, 접촉, `_nextmove/` 학습 장면과 홀드 색) | 서버 `~/dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol` | 346MB | 모든 한 수, 루트 결과의 입력. `config.yaml` 포함 |
| 팀 등반 구간 라벨 | `labels/lab_labels.csv` (서버 `~/dolj/lab_labels.csv`와 같음) | 20KB | `--labels`로 넘김 |
| 검증 영상 묶음 목록 | `configs/route_holdout.json` | | 검증 영상 28개(촬영 묶음 18개) |
| 홀드 시험 라벨 13장 | `labels/holdeval/` (외곽선 JSON, `manifest.csv`) | 6MB | 시험 사진(jpg)은 서버 `~/dolj/holdeval_root/frames` |
| 손 접촉 확인 라벨 113건 | `labels/contact_labels.csv` | | 이 라벨은 `processed_lab_rtmw_occ_segsmall`의 홀드 번호 기준 |
| 홀드 모델 가중치 | 서버 `~/dolj/climb-exp-nm/runs/holdseg/climbinst_x2048/weights/best.pt`(공개 데이터만), `.../finetune_ours/weights/best.pt`(미세조정) | 각 120MB | |
| 사람 분할 가중치 | 서버 `~/dolj/climb-exp-nm/models/yolo11x-seg.pt` | | 볼륨 채점에 사용 |
| 팀원 라벨 표 사본, 자동 추출 표 | 서버 `~/dolj/team_cross`, `~/dolj/team_auto_colour`, `~/dolj/team_auto_all` | 22MB | 교차 비교용. 원본 `~/jeayoung`은 읽기만 |
| 같은 벽, 같은 문제 점검 결과 | 서버 `~/dolj/wall_match` | 5MB | 누설 점검용 |
| 원본 영상 | 팀 Drive (서버 사본 `~/dolj/videos_lab_raw`) | 수 GB | 처음부터 다시 만들 때만 |
| ClimbInst 공개 데이터 | 서버 `~/dolj/climbinst` | 4.1GB | 홀드 모델 재학습 때만 (CC BY-NC-SA 4.0) |

## 2. 실행 환경 (서버)

```bash
ssh <팀 계정>@<GPU 서버>
cd <이 저장소>/ai/climbexp                      # 또는 ~/dolj/climb-exp-nm
PY=~/climb-exp/.venv/bin/python                  # 모든 결과를 낸 파이썬 환경
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=8  # 팀은 GPU 3만 쓰고, 공용 서버라 스레드 수를 제한
CFG=~/dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol/config.yaml
LAB=labels/lab_labels.csv
```

주의: 아래 명령은 결과 CSV를 자료 폴더의 `_nextmove/`에 씁니다. 기존 결과를 지키려면 자료 폴더를 복사해 쓰고, 복사본의 `config.yaml` 안 `output_dir`을 바꾸세요.

## 3. 지표 정의

| 지표 | 뜻 |
|---|---|
| k개 안 적중률 (재현율@k) | 추천 k개 안에 정답(움직인 손발, 그 홀드) 한 쌍이 든 장면 비율. 대표는 k = 5 |
| 움직일 손발 맞힌 비율 | 모델 확률을 손발별로 합쳐 고른 손발이 실제로 움직인 손발인 비율 |
| MRR | 정답 순위의 역수 평균 |
| 후보 쌍 AUC | 정답 쌍이 나머지 후보 쌍보다 높은 점수를 받는 비율 (장면별 평균 또는 모든 장면의 쌍을 모아서) |
| 확신도 AUC | 확신도(상위 k개 후보의 소프트맥스 확률 합)가 "k개 안 적중" 장면을 가려내는 정도 |
| 루트 정밀도, 재현율, F1 | 추천 루트 홀드 중 실제로 잡은 비율, 실제로 잡은 홀드(5장면 이상 머문 홀드) 중 루트에 든 비율, 둘의 조화평균. 출발과 꼭대기 홀드는 빼고, 꼭대기에 못 가면 0 |
| 홀드 검출 재현율, 정밀도 | 예측 외곽선이 사람 외곽선과 IoU 0.5 이상이면 맞음. 사람이 그린 것 중 찾은 비율, 찾은 것 중 진짜인 비율 |

## 4. 본 평가 조건

- 한 수: 개발 영상 1,203장면(손을 떼기 전, 다음 동작 2초 안), 촬영 묶음 5겹 교차 검증, 시드 0 / 1 / 2 평균. 후보는 손발 4개 × 그 영상의 홀드 전부(약 400쌍)
- 루트: 개발 영상 132개(5겹), 검증 영상 28개(개발 전체로 학습), 시드 3개

## 5. 결과별 명령

### 한 수 적중률, MRR, 손발 맞힌 비율, ROC (슬라이드 "보여 주는 개수별 적중률", "ROC 곡선과 AUC", "확신도가 높을수록", "움직일 손발을 알려 주면")

```bash
for s in 0 1 2; do
  $PY -u scripts/route_feet.py --config $CFG --labels $LAB --beam 50 --b-cost limbnorm --foot-band \
      --step-only --split dev --seed $s > step_s$s.log
done
grep -h "B joint top-k\|mean reciprocal\|LIMB: model" step_s?.log   # 1/3/5/10개 안, MRR, 손발 맞힌 비율
$PY scripts/step_curves.py --dir ~/dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol/_nextmove --out ./plots
```

- 결과: 1 / 3 / 5 / 10개 안 11.6 / 28.2 / 40.2 / 55.2%, MRR 0.255, 손발 34%, 후보 쌍 AUC 0.96, 확신도 AUC(k = 3/5/10) 0.60 / 0.64 / 0.63
- `step_scores_dev_s<seed>.csv`: 장면별 정답 순위, 확신도, 손발을 알려 줄 때 순위(`g_rank`, 가까운 순 `g_drank`, 가까운 위쪽 순 `g_urank`)
- 같은 로그의 `ROUTE COLOUR` 줄: 후보를 문제 색 홀드로 좁혔을 때

### 홀드 색 효과 (슬라이드 "홀드 색이 하는 일")

위 명령에 `--no-colour`를 더하면 색 특징을 뺀 모델입니다. 결과: 5개 안 40.2% → 24.2%.

### 점수 매기는 방법과 신경망 설정 (슬라이드 "점수를 매기는 방법 비교", "신경망 설정을 고른 근거")

`--scorer linear|gbdt|lambdarank`(기본 `mlp`), `--hp '{"hidden": 128, "layers": 3}'`처럼 바꿔 같은 명령을 돌립니다. 키 목록은 `scripts/nextmove_holdmodel.py`의 `HP`.

### 누설 점검 (같은 문제가 학습과 시험에 섞이는지)

```bash
$PY scripts/wall_match.py --config $CFG --out ~/dolj/wall_match --workers 16
$PY scripts/problem_match.py --config $CFG --labels $LAB --wall ~/dolj/wall_match
# 한 수: 묶음을 합쳐 다시 나누기
$PY -u scripts/route_feet.py ... --step-only --split dev --seed $s --group-map ~/dolj/wall_match/group_map_problem.csv
# 루트 검증: 같은 문제/벽인 개발 영상을 학습에서 빼기
$PY -u scripts/route_feet.py ... --skip-b --feet-route --split holdout --seed $s --exclude-videos ~/dolj/wall_match/excl_problem.txt
```

### 루트 추천 (슬라이드 "루트 추천 점수의 위치", "루트를 여러 개 보여 주면")

```bash
for sp in dev holdout; do for s in 0 1 2; do
  $PY -u scripts/route_feet.py --config $CFG --labels $LAB --beam 50 --b-cost limbnorm --foot-band \
      --skip-b --feet-route --split $sp --seed $s > route_${sp}_s$s.log
done; done
N=~/dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol/_nextmove
$PY scripts/route_compare.py $(for p in AB A-rule greedy random oracle-k oracle-colour; do \
    echo --variant "$p=$N/route_feet_dev_b50_s?_limbnorm_band_skipb_fr.csv:$p"; done)
```

- AB가 우리 추천(손 전용 MLP + 동적 계획법, 발은 한 수 MLP + 빔 탐색). greedy, random은 기준선, oracle-k, oracle-colour는 상한
- CSV의 `k<K>_hand_R`, `k<K>_hand_P`: 점수가 좋은 루트 K개를 합쳤을 때의 재현율, 정밀도
- 결과(개발): 손 F1 0.37, 발 F1 0.26, 손 정밀도 58%, 재현율 34%, 꼭대기 도달 96%. 검증: 0.29 / 0.22, 86%
- 문제 색을 출발 홀드만으로 정할 때: `--colour-start-only`

### 홀드 검출 (슬라이드 "홀드 찾기는 얼마나 맞을까")

```bash
$PY scripts/holdeval_score.py --root ~/dolj/holdeval_root --labels labels/holdeval \
    --model climbinst=~/dolj/climb-exp-nm/runs/holdseg/climbinst_x2048/weights/best.pt \
    --model finetune=~/dolj/climb-exp-nm/runs/holdseg/finetune_ours/weights/best.pt
$PY scripts/volume_score.py --root ~/dolj/holdeval_root --labels labels/holdeval \
    --model ~/dolj/climb-exp-nm/runs/holdseg/finetune_ours/weights/best.pt \
    --people-weights ~/dolj/climb-exp-nm/models/yolo11x-seg.pt --vol-min 4
```

우리 암장 6장(번호 루트 0xx, 1xx)과 다른 촬영지 7장을 따로 보려면 라벨 폴더를 나눠서 돌립니다(서버 `~/dolj/hl_route`, `~/dolj/hl_other`). 결과: 미세조정 홀드 재현율 92.9 / 91.3%, 정밀도 92.6 / 94.0%.

### 손 접촉 판정 (슬라이드 "자동 판정은 얼마나 맞을까")

```bash
$PY scripts/contact_snap.py --config ~/dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segsmall/config.yaml \
    --labels $LAB --contact-labels labels/contact_labels.csv
```

출력의 `auto right`: 등반 중간 92.9%(39/42). 라벨은 segsmall 홀드 번호라 segvol로 볼 때는 `--config <segvol>` `--label-root <segsmall 경로>`를 같이 줍니다.

### 팀원 모델과 교차 비교 (2×2, 사람 표시 자료 ROC)

```bash
# 우리 자동 추출 자료를 팀원 표 형식으로
$PY scripts/team_table.py --config $CFG --labels $LAB --out ~/dolj/team_auto_colour/run
$PY scripts/team_table.py --config $CFG --labels $LAB --out ~/dolj/team_auto_all/run --route all
# 우리 모델 (각 표 폴더의 run/ 안에서 실행, 팀원 knn.py를 읽음)
cd ~/dolj/team_cross/run && $PY <이 폴더>/scripts/team_cross.py --team ~/dolj/team_cross --holds touched --save human_touched.npz
#   --holds route (문제 홀드 전부), 자동 자료는 --team ~/dolj/team_auto_colour / team_auto_all
# 팀원 트랜스포머: 각 run/ 안에서 HOLDS=touched STEPS=4000 ~/pose_cmp/venv/bin/python ../tf_curve.py quick
$PY scripts/cross_roc.py --dir <npz 폴더> --k-curves human_route --out rock_team.png
```

채점은 팀원 방식(맞는 손발, 정답에서 팔 길이 0.15배 안의 홀드)이고, 팀원 표에 색이 없어 우리 모델도 색 정보 없이 학습합니다. 본 평가 숫자와 직접 비교하지 않습니다.

## 6. 자료를 처음부터 다시 만들 때

서버 `~/dolj/segvol_chain.sh`가 전체 순서입니다: 홀드 재검출(`holds_reseg.py`, 미세조정 가중치) → 접촉(`contacts_rerun.py`) → 코퍼스(`stance_corpus.py`) → 학습 장면(`nextmove_dataset.py`) → 홀드 색(`nextmove_colour.py`) → 기준선(`nextmove_baselines.py`) → 한 수, 루트 평가. 관절(RTMW-x)은 `scripts/pose_swap.py`로 붙입니다.
