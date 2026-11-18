# 2D 다음 동작 예측 실험 (유진, 2026-11-03 ~ 11-11)

등반 영상에서 관절 좌표를 뽑고, **과거 1초(30장)를 보고 0.1·0.27·0.5·1초 뒤(3·8·15·30장 뒤) 자세를 맞히는** 모델을 만들었다. 뼈대만 쓴 모델과, 홀드 정보를 넣은 모델을 비교했다.

- 자세한 방법: `2D 연속 프레임 학습 가이드 v2.md` (0장 한눈에 보기 → 2장 단계별)
- 돌릴 때마다 남긴 결과: `2D 성능 기록.md` (1~10차시 뼈대만, 11~16차시 홀드 넣기. 맨 위 '숫자 읽는 법'·'한눈에 보기'·'결론')
- 나눔표(학습검증 5조각 / 평가 A / 평가 B / 안씀): `나눔표.csv` (v6)

## 결과 한 줄씩

| | 결과 | 근거 (성능 기록) |
| --- | --- | --- |
| 포즈 모델 | MediaPipe heavy → **RTMW-l** (놓침 4.8% → 0.5%, 좌우 뒤바뀜 1.7 → 0, 발 오차 24.0 → 16.3px. 팔은 RTMW가 더 틀림) | 가이드 5단계 |
| 최고 모델 | **MLP 설정 F (뼈대만)**: 관절 평균 위치 오차(MPJPE) 1초 뒤 0.314 (약 16cm) | 3·4차시 |
| 기준선 대비 | '그대로 복사'(0.346)보다 1초 뒤 9.3%, 0.5초 뒤 8.6% 덜 틀림. 손 떼는 순간 손목 15%, 발목 17% 덜 틀림. '같은 속도로 계속'은 1.403으로 4배 나쁨 | 1·3·8차시 |
| 뼈대로 더 해 본 것 | 설정 6개, MSE vs Huber, GRU 5개, 귀 추가, 비스듬·측면 추가, 손 3점 빼기 → MLP F보다 나은 것 없음 | 2~10차시 |
| 홀드 넣기 | 넣으면 오히려 나빠짐 (1초 0.314 → 0.326). 넣는 방식을 바꿔도(0.317) 진짜 맵 = 다른 벽 맵(가짜), 반칙으로 '실제로 잡은 홀드'를 알려줘도 0.316 | 11~16차시 |
| 홀드가 나빠진 이유 | **확인:** 모델이 홀드를 학습 데이터에서만 통하는 방식으로 씀 (다른 영상 홀드로 바꾸면 학습 창 +0.020, 검증 창 +0.002). **가설 (확인 안 함):** 홀드 배치가 영상마다 달라서(홀드 값만으로 같은 영상 70% 구별) 학습 영상별 움직임을 외웠을 것 | 13~15차시 |
| 홀드 맵 | 손발이 도착한 자리 근처에 맵의 홀드가 있던 비율 64~71% (아무 데나 찍으면 37~46%). 같은 16개 영상에서 직접 라벨한 맵과 예전 홀드 모델 맵이 비슷 (손 71% vs 70%) | 14차시 |
| 홀드 원인 | 홀드 정보 자체의 문제인지, 지금 모델·학습 방식이 홀드를 못 쓰는 건지 **아직 못 가림 → 원인 확인 예정** (손 떼는 순간만 따로 학습, 다음 홀드 고르기 등) | 성능 기록 맨 위 '결론' |
| 아직 안 한 것 | 평가 A·B 채점 (마지막 모델로 한 번만), 큰 모델 파인튜닝, 손 떼는 순간만 따로 학습, '어느 홀드로 가나' 고르기 | 가이드 0장 |

## 폴더

```
2D 성능 기록.md, 2D 연속 프레임 학습 가이드 v2.md, 나눔표.csv
scripts/continuous2d/   스크립트 (아래 표)
out/                    결과 중 글·표(txt, csv)만. 큰 파일·영상·사진은 뺌
```

| 단계 | 스크립트 | 결과 (이 폴더에 있는 것) |
| --- | --- | --- |
| 9. 나누기 | `build_split.py` (이전 표 `나눔표_v1.csv`·`나눔표_v4.csv`로 그룹 자리 고정), `check_split_leak.py` | `나눔표.csv`, `out/windows/split_check.txt` |
| 5. 포즈 모델 고르기 | `pose_common.py`, `pose_compare_gt.py`, `pose_compare_sample.py`, `pose_compare_hands.py`, `pose_rescore.py` | `out/pose_compare/*summary.txt`, `*metrics.csv` |
| 6. 관절 뽑기 | `extract_rtmw.py` | (좌표 파일은 큼, 안 올림) |
| 7. 좌표 정리·채점 | `clean_pose.py`, `make_pose_fix_sheet.py` + `pose_fix_template.html`, `split_pose_fix.py`, `score_pose_fix.py`, `fit_score_mask.py` | `out/pose_fix_v2/채점_검증용.txt`, `점수기준_맞추기.txt` |
| 8. 학습 데이터 | `window_data.py`, `build_windows.py` | `out/windows/count.txt` |
| 10·11. 학습·채점 | `prep_train10.py`, `train_mlp.py` (MLP·GRU), `baseline_vel.py`, `check_label_noise.py`, `release_score.py` | `out/train10/` (실행마다 `score.txt`, `fold_log.csv`, 로그, `release_*`) |

### 홀드 넣기 실험 (13단계, 11~16차시) — 진행 중

뼈대 다음 동작 모델에 홀드 맵을 입력으로 넣어 본 실험. **지금까지는 뼈대만보다 조금 나빴고, 원인은 확인 중**이다 (`2D 성능 기록.md` 맨 위 '결론'). 스크립트는 뼈대 파이프라인과 같은 `scripts/continuous2d/`에 있고, 이름이 `hold_`·`train_hold`·`score_hold`로 시작하거나 아래 표에 있는 것이 이 실험용이다. (별도의 폴더 분리 하지 않았음)

| 할 일 | 스크립트 | 결과 (이 폴더에 있는 것) | 차시 |
| --- | --- | --- | --- |
| 빈 벽 사진 | `make_wall.py` | (사진은 안 올림) | - |
| 예전 홀드 검출 모델 결과 | `hold_predict.py` | (결과 파일은 안 올림) | - |
| 같은 벽 묶기 | `wall_groups.py` | `out/wall_groups/벽_묶음.csv`, `짝비교.csv`, `확인할_것.md` | - |
| 홀드 맵 만들기 (직접 라벨 16개 영상 + 모델 결과) | `build_hold_maps.py` (벽 라벨은 `../1026_hold-detect/data/new_walls_11/new_walls_11_coco.json`) | `out/hold_maps/maps_log.csv` | 11·12 |
| 창마다 홀드 특징 (손발 근처 14개) | `hold_features.py` | `out/hold_maps/hold_feat_log.csv` | 11·12 |
| 뼈대만 vs 뼈대+홀드 학습·채점 | `train_hold.py`, `score_hold.py` | `out/train13/score_human16.txt`, `score_full.txt`, 실행마다 `score.txt`·`fold_log.csv` | 11·12 |
| 다음 홀드가 후보에 드나 | `hold_coverage.py` | `out/train13/coverage.txt` | 12 |
| 학습에서 본 벽 vs 처음 보는 벽 | `hold_seen_wall.py` | `out/train13/seen_wall.txt` | 13 |
| 도착 자리에 맵 홀드가 있나 / 같은 영상에서 직접 라벨 vs 모델 맵 | `hold_check_arrival.py`, `hold_check_label.py` | `out/train13/check_arrival.txt`, `check_label.txt` | 14 |
| 홀드 값만으로 영상 구별되나 | `hold_fingerprint.py` | `out/train13/fingerprint.txt` | 14 |
| 넓힌 후보 24개, 가짜 맵(`--fake`), 반칙 상한(`--oracle color/route`) | `hold_features_wide.py` | (특징 파일은 안 올림) | 15·16 |
| 홀드마다 같은 신경망, 학습 창 오차, 홀드 바꿔 넣기·평균값 넣기 | `train_hold2.py` | `out/train13b/` 실행마다 `score.txt`·`fold_log.csv` | 15·16 |
| 뼈대만 / 홀드 / 가짜 맵 / 반칙 한꺼번에 채점 | `score_hold2.py` | `out/train13b/score.txt` | 15·16 |

## 안 올린 것

| 무엇 | 왜 |
| --- | --- |
| 영상, 빈 벽 사진(`out/wall`), 포즈 비교 그림, 확인 영상, 장면 그림, 같은 벽 묶음 그림 | 사람이 나오는 사진·영상, 용량 |
| 관절 좌표(`out/pose_rtmw`, `pose_clean`), 창 데이터(`front_trainval.npz`, `frames.npz`), 예측(`oof_pred.npz`, `folds/`) | 수백 MB~GB. 스크립트로 다시 만들 수 있음 |
| 홀드 맵·특징 파일(`maps.pkl`, `hold_feat*.npz`), 예전 홀드 검출 모델 결과(`out/hold_v1`), 홀드 검출 모델 가중치 | 용량. 맵·특징은 스크립트로 다시 만들 수 있음. 홀드 검출 모델은 `../1026_hold-detect/` 쪽 |
| 라벨 원본 CSV(`doljabi_label_result_*.csv`), 관절 정답 CSV, 검토 안 된 4장까지 든 원본 벽 라벨 JSON | 팀·사람이 만든 원본 데이터 (올릴지는 따로 정함). 검토 끝 11장 벽 라벨은 `../1026_hold-detect/data/new_walls_11/`에 있음 |
| `pose_smoke.py`, `check_extract.py`, `export_pose_share.py`, `profile_csv.py`, `dup_content.py`, `make_checklist.py`, `clean_review.py`, `score_holdout.py` | 설치 확인·한 번 쓴 점검·팀원 전달용·나중 것으로 대체됨 |
| 10/28~29 실패 원인 실험 (`scripts/*.py`, `out/compare` 등) | 이번 정리(다음 동작 예측) 범위 밖 |

## 돌릴 때 주의

- 이 폴더 안의 파일(`out/…`, `나눔표.csv`)은 스크립트 위치 기준 상대경로로 찾는다. **폴더 밖 자료 7줄만 원래 컴퓨터 기준 절대경로**다 (아래 '나중에 정리할 것' 표). 벽 라벨은 옆 폴더 `../1026_hold-detect/`에서 상대경로로 읽는다
- 라벨 CSV는 `build_split.py`에 실행할 때 경로를 넘긴다 (박힌 경로 없음)
- 환경 세 개: 포즈 뽑기·비교는 `.venv_pose` (onnxruntime-gpu, rtmlib), 전처리·점검은 `.venv` (numpy·pandas·opencv, MediaPipe 비교 포함), 학습은 `C:\ssafy\ai\.venv` (torch, CUDA). 환경은 올리지 않음
- 데이터(영상·라벨)는 안 들어 있어서 이 폴더만으로는 처음부터 다시 돌릴 수 없다. 숫자 확인은 `out/`의 txt로
- 포즈 모델 비교(`pose_compare_*.py`, 5단계)는 RTMW-l로 정한 근거를 남기는 기록용. 다시 돌리려면 실패 영상·프레임 시각 파일, 고친 정답 점(`pose_fix_input.csv`), 예전 MediaPipe 결과(`out/pose/pose_2d.csv`), 샘플 원본 영상 20개가 필요한데 모두 안 올림 (영상은 사람이 나오고, 나머지는 영상 없이는 못 씀)
- 벽 라벨은 `../1026_hold-detect/data/new_walls_11/new_walls_11_coco.json`을 읽는다 (`build_hold_maps.py`의 `LABEL`). 검토 끝 11장만 든 파일로, 실험 때 쓴 15장짜리 원본 JSON(검토 안 된 4장 포함, 그중 `20261026_213139`는 홀드 검출 모델 테스트셋)에서 11장을 뽑은 것이고 라벨이 똑같다 (영상마다 홀드·볼륨·다운홀드·테이프 개수가 맵 만들 때 기록과 같은 것 확인). 맵을 다시 만들려면 빈 벽 사진(`out/wall/`, 안 올림)이 더 필요하다

## 나중에 정리할 것

자료가 로컬·구글 드라이브·팀 공유 드라이브에 흩어져 있고 이미 올라간 것도 있어서, **팀 공유 드라이브에 한 번에 정리(중복 확인)한 뒤 아래 7줄의 경로를 바꾼다.** 정리할 자료: 원본 영상, 포즈 비교 ①용 실패 영상·프레임 시각 파일, 빈 벽 사진(사람 가린 것), 예전 홀드 검출 모델 가중치 (`../1026_hold-detect/README.md` 참고). 벽 라벨은 이미 `../1026_hold-detect/data/new_walls_11/`에 있어서 정리 대상이 아님.

| 스크립트 (줄) | 변수 | 지금 경로 | 무엇 |
| --- | --- | --- | --- |
| `extract_rtmw.py` (30) | `VIDEO_DIR` | `H:\내 드라이브\돌잡이_영상\03_작업완료` | 원본 영상 |
| `make_wall.py` (20) | `VIDEO_DIR` | 〃 | 〃 |
| `make_pose_fix_sheet.py` (23) | `VIDEO_DIR` | 〃 | 〃 |
| `pose_compare_sample.py` (20) | `VIDEO_DIR` | 〃 | 〃 |
| `pose_compare_gt.py` (17) | `SRC` | `C:\Users\SSAFY\Downloads\파일들` | 포즈 비교 ①용 실패 영상 `20261026_202928.mp4`, `fail_timestamps.csv` |
| `pose_compare_hands.py` (61) | `score_gt` 안 `src` | 〃 | 〃 |
| `hold_predict.py` (19) | `MODEL` | `C:\ssafy\ai\runs\detect_v1_640\weights\best.pt` | 예전 홀드 검출 모델 |

## 저장소에 없는 것 (11/11 업로드 기준)

- 위에 적힌 `out/` 은 저장소 `.gitignore` 의 `out/` 규칙 때문에 올라가지 않았다. `out/…` 파일(실행별 `score.txt`·`fold_log.csv` 등)은 유진 로컬에만 있고, 숫자는 `2D 성능 기록.md` 에 있다.
