# 10/25 홀드 데이터셋 준비·PanClimb 분류기

## 작업 환경과 홀드 데이터셋 변환·검사 스크립트

- 지라: S15P31A203-211
- CVAT·VIA 라벨을 COCO로 바꾸고, 데이터셋 검사·평가 분할·초벌 라벨·작업자 일치도를 계산

| 파일 |
| --- |
| `requirements.txt` |
| `scripts/check_dataset.py` |
| `scripts/cvat_to_coco.py` |
| `scripts/via_to_coco.py` |
| `scripts/split_eval.py` |
| `scripts/prelabel.py` |
| `scripts/agreement.py` |
| `labels/cvat_labels.json` |
| `data/split.json` |

## PanClimb 12클래스 홀드 분류기 학습·우리 벽 적용

- 지라: S15P31A203-222
- PanClimb 공개 데이터로 ResNet50 12클래스 분류기를 학습하고 우리 암장 사진에 적용
- 노션: [PanClimb 12클래스 홀드 분류기 (ResNet50)](https://app.notion.com/p/409239a7dca7816a8983e1d0570f10d2)

| 파일 |
| --- |
| `scripts/holdcls_train.py` |
| `scripts/holdcls_apply.py` |

## 홀드 당김 방향 자동 추정 1차와 방향 라벨 가이드 v1

- 지라: S15P31A203-208
- 홀드 축·입술 그림자로 당김 방향을 규칙 추정

| 파일 |
| --- |
| `scripts/auto_direction.py` |
| `scripts/lip_shading_check.py` |
| `labels/guide_direction_v1.md` |
