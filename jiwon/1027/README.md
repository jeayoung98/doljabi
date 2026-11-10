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
