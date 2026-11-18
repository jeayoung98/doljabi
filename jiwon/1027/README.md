# 10/27 정답 자동 전파·유형 재학습

## 다른 각도 사진으로 정답 자동 전파·정확도 검증

- 지라: S15P31A203-214
- 한 장에 찍은 홀드 정답을 같은 벽 다른 각도 사진으로 옮기고 검토
- 노션: [홀드 유형 정답 데이터 늘리기 (다른 각도 자동 전파)](https://app.notion.com/p/409239a7dca78191bb56da435b64c8f7)

| 파일 |
| --- |
| `scripts/propagate_labels.py` |
| `scripts/propagate_eval.py` |
| `scripts/propagate_review.py` |
| `tools/propagate_review.html` |

## 혼합 정답지 사진별 분리와 공개 데이터 병합

- 지라: S15P31A203-215
- 여러 사진이 섞인 라벨 내보내기를 사진별로 나누고 공개 데이터와 합침

| 파일 |
| --- |
| `scripts/split_mixed_labels.py` |
| `scripts/public_merge.py` |

## 홀드 라벨러 서버·노트·검토 화면

- 지라: S15P31A203-212
- 라벨러 로컬 서버, 홀드 노트, 팀원 검토 화면
- 노션: [홀드 힘 방향 라벨링 (외곽선 8방향 pull/push)](https://app.notion.com/p/409239a7dca7819db68bf013f631d761)

| 파일 |
| --- |
| `scripts/hold_labeler.py` |
| `tools/hold_notes.html` |
| `tools/hold_reviewer.html` |
| `tools/홀드라벨_검토.html` |

## 늘린 데이터로 유형 재학습 (벽 하나씩 빼기)

- 지라: S15P31A203-223
- 1026 암장 데이터 묶음·깊이 노트북 생성, 벽 단위 교차 평가 재학습
- 노션: [늘린 데이터로 유형 재학습 (벽 하나씩 빼기)](https://app.notion.com/p/409239a7dca781c395f5dc1a1e95fb3b)

| 파일 |
| --- |
| `scripts/build_1026_bundle.py` |
| `scripts/build_1026_depth.py` |
| `scripts/make_1026_notebook.py` |
| `scripts/make_1026_depth_notebook.py` |
| `results/holdcls_spz_1026.log` |

## 10/27까지 홀드 작업 정리

- 지라: S15P31A203-209
- 홀드 검출·유형·방향 작업 정리 문서

| 파일 |
| --- |
| `1027_작업정리.md` |
| `작업폴더_README.md` |

## 그림·화면 모음 (포트폴리오용)

| 파일 | 내용 |
| --- | --- |
| `figures/exp1_01_EDA_표.png` | 실험 1 EDA: 벽·유형별 홀드 수 표 |
| `figures/exp1_02_EDA.png` | 실험 1 EDA: 유형 분포 |
| `figures/exp1_04_증강량.png` | 다른 각도 사진으로 늘어난 양 (홀드 하나당 몇 장) |
| `figures/exp1_05_전파_신뢰도.png` | 옮긴 라벨의 신뢰도 (템플릿 매칭 NCC) |
| `figures/exp1_06_유형별_크기.png` | 유형별 홀드 크기 (사진 대비, 로그) |
| `figures/exp1_07_유형별_예시.png` | 유형별 잘라낸 홀드 예시 8개씩 |
| `figures/exp1_08_다른각도_예시.png` | 같은 홀드를 다른 각도에서 본 증강 예시 |
| `figures/exp1_09_전파_겹침.png` | 다른 각도 사진으로 옮긴 라벨 겹쳐 보기 |
| `figures/exp1_10_결과_표.png` | 실험 1 결과 표 |
| `figures/exp1_12_결과.png` | 실험 1 결과 그래프 |
| `figures/propagate_check.jpg` | 정답 자동 전파 확인 |
| `figures/propagate_check_hardest.jpg` | 전파가 가장 어려웠던 경우 |
| `figures/propagate_split.jpg` | 여러 사진이 섞인 라벨 분리 |
| `figures/force_demo_hold5.png` | 힘 방향 표시 시범 (홀드 5개) |
